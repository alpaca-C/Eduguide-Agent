# Knowledge Graph — concept nodes, relation edges, SQLite-backed

from __future__ import annotations

import json
import logging
import re
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path

from src.sqlite_utils import connect as sqlite_connect

logger = logging.getLogger(__name__)


@dataclass
class ConceptNode:
    """A knowledge concept extracted from documents."""
    id: str
    name: str
    description: str
    category: str = ""          # e.g. "definition", "theorem", "method", "example"
    source_chunk_id: str = ""   # Primary chunk (where concept was first defined)
    related_chunk_ids: str = ""    # Comma-separated chunk IDs where concept is also discussed
    doc_filename: str = ""
    metadata: dict = field(default_factory=dict)
    name_norm: str = ""         # dedup key; see textnorm.normalize_concept_name
    owner_id: str = ""          # tenant that imported the evidence

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "description": self.description,
            "category": self.category,
            "source_chunk_id": self.source_chunk_id,
            "related_chunk_ids": self.related_chunk_ids,
            "doc_filename": self.doc_filename,
            "metadata": self.metadata,
            "name_norm": self.name_norm,
            "owner_id": self.owner_id,
        }


@dataclass
class RelationEdge:
    """A directed relationship between two concepts."""
    id: str
    source_id: str
    target_id: str
    relation_type: str         # one of pairing.RELATION_TYPES
    description: str = ""
    evidence_chunk_id: str = ""   # chunk that contains the quote below
    evidence_quote: str = ""      # verbatim passage supporting this edge
    owner_id: str = ""            # tenant that imported the evidence

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "source_id": self.source_id,
            "target_id": self.target_id,
            "relation_type": self.relation_type,
            "description": self.description,
            "evidence_chunk_id": self.evidence_chunk_id,
            "evidence_quote": self.evidence_quote,
            "owner_id": self.owner_id,
        }


_CONCEPT_COLS = (
    "id, name, description, category, source_chunk_id, related_chunk_ids, "
    "doc_filename, metadata_json, name_norm, owner_id"
)
_RELATION_COLS = (
    "id, source_id, target_id, relation_type, description, "
    "evidence_chunk_id, evidence_quote, owner_id"
)


def _concept_from_row(r) -> ConceptNode:
    return ConceptNode(
        id=r[0], name=r[1], description=r[2], category=r[3] or "",
        source_chunk_id=r[4] or "", related_chunk_ids=r[5] or "",
        doc_filename=r[6] or "", metadata=json.loads(r[7] or "{}"),
        name_norm=r[8] or "", owner_id=r[9] or "",
    )


def _relation_from_row(r) -> RelationEdge:
    return RelationEdge(
        id=r[0], source_id=r[1], target_id=r[2], relation_type=r[3],
        description=r[4] or "", evidence_chunk_id=r[5] or "",
        evidence_quote=r[6] or "", owner_id=r[7] or "",
    )


def _ensure_column(conn, table: str, column: str, ddl: str):
    cols = {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}
    if column not in cols:
        try:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {ddl}")
        except sqlite3.OperationalError as exc:
            # Two workers may migrate the same database at startup; the loser
            # sees "duplicate column name" and can safely continue.
            if "duplicate column" not in str(exc).lower():
                raise


class KnowledgeGraph:
    """SQLite-backed knowledge graph for a document set."""

    def __init__(self, db_path: str = ""):
        if db_path:
            p = Path(db_path)
            if p.is_dir() or p.suffix == "":
                p = p / "knowledge.db"
            p.parent.mkdir(parents=True, exist_ok=True)
            self._db_path = str(p)
        else:
            default_dir = Path(__file__).resolve().parent.parent.parent / "data"
            default_dir.mkdir(parents=True, exist_ok=True)
            self._db_path = str(default_dir / "knowledge.db")
        self._init_db()

    @property
    def db_path(self) -> str:
        return self._db_path

    def _init_db(self):
        with sqlite_connect(self._db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS concepts (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    description TEXT NOT NULL,
                    category TEXT DEFAULT '',
                    source_chunk_id TEXT DEFAULT '',
                    related_chunk_ids TEXT DEFAULT '',
                    doc_filename TEXT DEFAULT '',
                    metadata_json TEXT DEFAULT '{}',
                    created_at REAL NOT NULL
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS relations (
                    id TEXT PRIMARY KEY,
                    source_id TEXT NOT NULL,
                    target_id TEXT NOT NULL,
                    relation_type TEXT NOT NULL,
                    description TEXT DEFAULT '',
                    created_at REAL NOT NULL,
                    FOREIGN KEY (source_id) REFERENCES concepts(id),
                    FOREIGN KEY (target_id) REFERENCES concepts(id)
                )
            """)
            # Concept -> chapter mapping.  A concept can appear in several
            # chapters (defined in one, used in another), so this is a real
            # many-to-many table rather than a column on ``concepts``.
            # ``role`` is "primary" for the chapter that owns the evidence
            # chunk and "mention" for other chapters where the concept occurs.
            conn.execute("""
                CREATE TABLE IF NOT EXISTS concept_chapters (
                    doc_filename TEXT NOT NULL,
                    chapter_title TEXT NOT NULL,
                    concept_id TEXT NOT NULL,
                    role TEXT NOT NULL DEFAULT 'mention',
                    chunk_ids TEXT NOT NULL DEFAULT '',
                    position INTEGER NOT NULL DEFAULT 0,
                    updated_at REAL NOT NULL,
                    owner_id TEXT NOT NULL DEFAULT '',
                    PRIMARY KEY (owner_id, doc_filename, chapter_title, concept_id),
                    FOREIGN KEY (concept_id) REFERENCES concepts(id)
                )
            """)
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_concept_chapters_doc "
                "ON concept_chapters(doc_filename, chapter_title)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_concept_chapters_concept "
                "ON concept_chapters(concept_id)"
            )
            # ---- backward-compatible migration (old DBs keep working) ----
            _ensure_column(conn, "concepts", "name_norm", "TEXT DEFAULT ''")
            _ensure_column(conn, "relations", "evidence_chunk_id", "TEXT DEFAULT ''")
            _ensure_column(conn, "relations", "evidence_quote", "TEXT DEFAULT ''")
            _ensure_column(
                conn, "concept_chapters", "position", "INTEGER NOT NULL DEFAULT 0"
            )
            # Tenant isolation: every row records who imported it.
            _ensure_column(conn, "concepts", "owner_id", "TEXT NOT NULL DEFAULT ''")
            _ensure_column(conn, "relations", "owner_id", "TEXT NOT NULL DEFAULT ''")
            _ensure_column(
                conn, "concept_chapters", "owner_id", "TEXT NOT NULL DEFAULT ''"
            )

            conn.execute("CREATE INDEX IF NOT EXISTS idx_concept_name ON concepts(name)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_concept_name_norm ON concepts(name_norm)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_relation_src ON relations(source_id)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_relation_tgt ON relations(target_id)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_concept_owner ON concepts(owner_id)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_relation_owner ON relations(owner_id)")
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_concept_chapters_owner "
                "ON concept_chapters(owner_id, doc_filename)"
            )
            try:
                conn.execute(
                    "CREATE UNIQUE INDEX IF NOT EXISTS uq_relation "
                    "ON relations(source_id, target_id, relation_type)"
                )
            except sqlite3.IntegrityError:
                # An old graph may already contain duplicates; dedup on demand.
                logger.warning("KG: duplicate relations present, uq_relation not created; "
                               "run KnowledgeGraph.dedupe_relations() and reopen")
            conn.commit()

        self._backfill_name_norm()

    def _backfill_name_norm(self):
        """Fill name_norm for rows written before the column existed."""
        from .textnorm import normalize_concept_name

        with sqlite_connect(self._db_path) as conn:
            rows = conn.execute(
                "SELECT id, name FROM concepts WHERE name_norm IS NULL OR name_norm = ''"
            ).fetchall()
            if not rows:
                return
            conn.executemany(
                "UPDATE concepts SET name_norm=? WHERE id=?",
                [(normalize_concept_name(name), cid) for cid, name in rows],
            )
            conn.commit()

    # ---- Concepts ----
    def add_concept(self, concept: ConceptNode, owner_id: str = ""):
        from .textnorm import normalize_concept_name

        concept.name_norm = concept.name_norm or normalize_concept_name(concept.name)
        concept.owner_id = owner_id or concept.owner_id or ""
        now = time.time()
        with sqlite_connect(self._db_path) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO concepts(id, name, description, category, source_chunk_id, related_chunk_ids, doc_filename, metadata_json, created_at, name_norm, owner_id) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                (concept.id, concept.name, concept.description, concept.category,
                 concept.source_chunk_id, concept.related_chunk_ids, concept.doc_filename,
                 json.dumps(concept.metadata, ensure_ascii=False), now,
                 concept.name_norm, concept.owner_id),
            )
            conn.commit()

    def add_concepts_batch(self, concepts: list[ConceptNode], owner_id: str = ""):
        from .textnorm import normalize_concept_name

        now = time.time()
        rows = []
        for c in concepts:
            c.name_norm = c.name_norm or normalize_concept_name(c.name)
            c.owner_id = owner_id or c.owner_id or ""
            rows.append((c.id, c.name, c.description, c.category, c.source_chunk_id,
                         c.related_chunk_ids, c.doc_filename,
                         json.dumps(c.metadata, ensure_ascii=False), now,
                         c.name_norm, c.owner_id))
        with sqlite_connect(self._db_path) as conn:
            conn.executemany(
                "INSERT OR REPLACE INTO concepts(id, name, description, category, source_chunk_id, related_chunk_ids, doc_filename, metadata_json, created_at, name_norm, owner_id) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                rows,
            )
            conn.commit()

    def get_concept_by_norm(self, name_norm: str, owner_id: str = "") -> ConceptNode | None:
        if not name_norm:
            return None
        sql = f"SELECT {_CONCEPT_COLS} FROM concepts WHERE name_norm = ?"
        params: list = [name_norm]
        if owner_id:
            sql += " AND owner_id = ?"
            params.append(owner_id)
        sql += " LIMIT 1"
        with sqlite_connect(self._db_path) as conn:
            row = conn.execute(sql, params).fetchone()
        return _concept_from_row(row) if row else None

    def upsert_concept(self, concept: ConceptNode, owner_id: str = "") -> ConceptNode:
        """Insert, or merge into the existing node with the same normalized name.

        Merge rules: keep the first source_chunk_id and doc, keep the first
        non-empty description, union the related chunk ids.
        """
        from .textnorm import normalize_concept_name

        owner = owner_id or concept.owner_id or ""
        concept.name_norm = concept.name_norm or normalize_concept_name(concept.name)
        existing = self.get_concept_by_norm(concept.name_norm, owner_id=owner)
        if existing is None:
            self.add_concept(concept, owner_id=owner)
            return concept

        merged_ids: list[str] = []
        for cid in (existing.source_chunk_id + "," + existing.related_chunk_ids).split(","):
            cid = cid.strip()
            if cid and cid not in merged_ids:
                merged_ids.append(cid)
        for cid in (concept.source_chunk_id + "," + concept.related_chunk_ids).split(","):
            cid = cid.strip()
            if cid and cid not in merged_ids:
                merged_ids.append(cid)
        if not merged_ids:
            merged_ids = [existing.source_chunk_id] if existing.source_chunk_id else []

        source = merged_ids[0] if merged_ids else existing.source_chunk_id
        related = ",".join(merged_ids[1:])
        description = existing.description or concept.description
        with sqlite_connect(self._db_path) as conn:
            conn.execute(
                "UPDATE concepts SET description=?, source_chunk_id=?, related_chunk_ids=? "
                "WHERE id=?",
                (description, source, related, existing.id),
            )
            conn.commit()
        existing.description = description
        existing.source_chunk_id = source
        existing.related_chunk_ids = related
        return existing

    def dedupe_relations(self) -> int:
        """Collapse (source, target, type) duplicates, then add the unique index."""
        with sqlite_connect(self._db_path) as conn:
            before = conn.execute("SELECT COUNT(*) FROM relations").fetchone()[0]
            conn.execute(
                "DELETE FROM relations WHERE rowid NOT IN ("
                " SELECT MIN(rowid) FROM relations"
                " GROUP BY source_id, target_id, relation_type)"
            )
            conn.execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS uq_relation "
                "ON relations(source_id, target_id, relation_type)"
            )
            conn.commit()
            after = conn.execute("SELECT COUNT(*) FROM relations").fetchone()[0]
        return before - after

    def delete_self_loops(self) -> int:
        """Remove edges whose endpoints are the same node. Returns count removed."""
        with sqlite_connect(self._db_path) as conn:
            cur = conn.execute("DELETE FROM relations WHERE source_id = target_id")
            conn.commit()
            n = cur.rowcount
        if n:
            logger.info("KG: removed %d self-loop relations", n)
        return n

    def set_description_if_empty(self, concept_id: str, description: str) -> bool:
        """Fill in a missing description without overwriting an existing one."""
        if not description:
            return False
        with sqlite_connect(self._db_path) as conn:
            cur = conn.execute(
                "UPDATE concepts SET description=? WHERE id=? "
                "AND (description IS NULL OR description='')",
                (description, concept_id),
            )
            conn.commit()
            return cur.rowcount > 0

    def _update_concept_chunks(self, concept_id: str, *, source_chunk_id: str = "",
                                related_chunk_ids: str = ""):
        """Update a concept's chunk linkage (used by post-processing)."""
        with sqlite_connect(self._db_path) as conn:
            conn.execute(
                "UPDATE concepts SET source_chunk_id=?, related_chunk_ids=? WHERE id=?",
                (source_chunk_id, related_chunk_ids, concept_id),
            )
            conn.commit()

    def get_concept(self, concept_id: str, owner_id: str = "") -> ConceptNode | None:
        sql = f"SELECT {_CONCEPT_COLS} FROM concepts WHERE id = ?"
        params: list = [concept_id]
        if owner_id:
            sql += " AND owner_id = ?"
            params.append(owner_id)
        with sqlite_connect(self._db_path) as conn:
            row = conn.execute(sql, params).fetchone()
        return _concept_from_row(row) if row else None

    def get_all_concepts(self, owner_id: str = "") -> list[ConceptNode]:
        sql = f"SELECT {_CONCEPT_COLS} FROM concepts"
        params: list = []
        if owner_id:
            sql += " WHERE owner_id = ?"
            params.append(owner_id)
        sql += " ORDER BY name"
        with sqlite_connect(self._db_path) as conn:
            rows = conn.execute(sql, params).fetchall()
        return [_concept_from_row(r) for r in rows]

    def get_concepts_by_doc(
        self, doc_filename: str, owner_id: str = "",
    ) -> list[ConceptNode]:
        """Concepts for one document, without loading the whole graph."""
        if not doc_filename:
            return []
        sql = f"SELECT {_CONCEPT_COLS} FROM concepts WHERE doc_filename = ?"
        params: list = [doc_filename]
        if owner_id:
            sql += " AND owner_id = ?"
            params.append(owner_id)
        sql += " ORDER BY name"
        with sqlite_connect(self._db_path) as conn:
            rows = conn.execute(sql, params).fetchall()
        return [_concept_from_row(r) for r in rows]

    def get_concepts_for_chunks(
        self, doc_filename: str, chunk_ids: set[str], owner_id: str = "",
    ) -> list[ConceptNode]:
        """Concepts whose source or related chunks belong to this document.

        ``get_concepts_by_doc`` only returns concepts *owned* by the document.
        A concept deduplicated across documents keeps the first document as
        its owner, so it would be invisible in the second document's quiz.
        Filtering by actual chunk ids catches those cross-document mentions.
        """
        if not doc_filename or not chunk_ids:
            return []
        base_ids = {re.sub(r"_v\d+$", "", cid) for cid in chunk_ids if cid}
        # Candidate narrowing in SQL; exact id intersection happens below
        # because a comma-separated related list cannot be indexed.
        prefix = f"{doc_filename}_"
        owner_clause = " AND owner_id = ?" if owner_id else ""
        params: list = [doc_filename, prefix, prefix]
        if owner_id:
            params.append(owner_id)
        with sqlite_connect(self._db_path) as conn:
            rows = conn.execute(
                f"SELECT {_CONCEPT_COLS} FROM concepts "
                "WHERE (doc_filename = ? "
                "   OR instr(source_chunk_id, ?) > 0 "
                f"   OR instr(related_chunk_ids, ?) > 0){owner_clause}",
                params,
            ).fetchall()
        found: list[ConceptNode] = []
        for row in rows:
            concept = _concept_from_row(row)
            ids = {
                re.sub(r"_v\d+$", "", cid.strip())
                for cid in (
                    concept.source_chunk_id + "," + concept.related_chunk_ids
                ).split(",")
                if cid.strip()
            }
            if ids & base_ids:
                found.append(concept)
        return found

    # ---- Concept <-> chapter mapping ----

    def replace_concept_chapters(
        self, doc_filename: str, rows: list[dict], owner_id: str = "",
    ) -> int:
        """Replace one document's concept -> chapter mapping atomically.

        ``rows`` carry ``chapter_title``, ``concept_id``, ``role`` and
        ``chunk_ids``.  ``chunk_ids`` is a comma-separated list of the
        concept's evidence chunks inside that chapter.
        """
        if not doc_filename:
            return 0
        now = time.time()
        payload = [
            (
                doc_filename,
                str(row.get("chapter_title") or ""),
                str(row.get("concept_id") or ""),
                str(row.get("role") or "mention"),
                str(row.get("chunk_ids") or ""),
                int(row.get("position") or 0),
                now,
                owner_id,
            )
            for row in rows
            if row.get("chapter_title") and row.get("concept_id")
        ]
        owner_clause = " AND owner_id = ?" if owner_id else ""
        with sqlite_connect(self._db_path) as conn:
            conn.execute(
                f"DELETE FROM concept_chapters WHERE doc_filename = ?{owner_clause}",
                (doc_filename, owner_id) if owner_id else (doc_filename,),
            )
            if payload:
                conn.executemany(
                    "INSERT OR REPLACE INTO concept_chapters "
                    "(doc_filename, chapter_title, concept_id, role, chunk_ids, "
                    " position, updated_at, owner_id) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    payload,
                )
            conn.commit()
        return len(payload)

    def get_concept_chapters(
        self, doc_filename: str, chapter_title: str | None = None,
        owner_id: str = "",
    ) -> list[dict]:
        """Mapped concepts for a document, optionally one chapter.

        Returns rows enriched with the concept's name/description so callers
        do not need a second query.
        """
        if not doc_filename:
            return []
        where = ["cc.doc_filename = ?"]
        params: list = [doc_filename]
        if chapter_title is not None:
            where.append("cc.chapter_title = ?")
            params.append(chapter_title)
        if owner_id:
            where.append("cc.owner_id = ?")
            params.append(owner_id)
        sql = (
            "SELECT cc.chapter_title, cc.concept_id, cc.role, cc.chunk_ids, "
            "       cc.position, c.name, c.description, c.category "
            "FROM concept_chapters cc JOIN concepts c ON c.id = cc.concept_id "
            f"WHERE {' AND '.join(where)} "
            "ORDER BY cc.chapter_title, "
            "         CASE cc.role WHEN 'primary' THEN 0 ELSE 1 END, "
            "         cc.position, c.name"
        )
        with sqlite_connect(self._db_path) as conn:
            rows = conn.execute(sql, params).fetchall()
        return [
            {
                "chapter_title": r[0],
                "concept_id": r[1],
                "role": r[2],
                "chunk_ids": r[3] or "",
                "position": r[4] or 0,
                "name": r[5],
                "description": r[6] or "",
                "category": r[7] or "",
            }
            for r in rows
        ]

    def delete_concept_chapters_for_doc(
        self, doc_filename: str, owner_id: str = "",
    ) -> int:
        if not doc_filename:
            return 0
        owner_clause = " AND owner_id = ?" if owner_id else ""
        with sqlite_connect(self._db_path) as conn:
            cur = conn.execute(
                f"DELETE FROM concept_chapters WHERE doc_filename = ?{owner_clause}",
                (doc_filename, owner_id) if owner_id else (doc_filename,),
            )
            conn.commit()
            return cur.rowcount or 0

    def delete_concept_chapters_for_chapter(
        self, doc_filename: str, chapter_title: str, owner_id: str = "",
    ) -> int:
        if not doc_filename or not chapter_title:
            return 0
        owner_clause = " AND owner_id = ?" if owner_id else ""
        params: list = [doc_filename, chapter_title]
        if owner_id:
            params.append(owner_id)
        with sqlite_connect(self._db_path) as conn:
            cur = conn.execute(
                "DELETE FROM concept_chapters "
                f"WHERE doc_filename = ? AND chapter_title = ?{owner_clause}",
                params,
            )
            conn.commit()
            return cur.rowcount or 0

    def search_concepts(
        self, query: str, limit: int = 10, owner_id: str = "",
    ) -> list[ConceptNode]:
        """Search concepts by name or description.

        Uses bidirectional LIKE matching:
        - concept contains query (for short keyword queries)
        - query contains concept (for long NL queries)
        """
        owner_clause = " AND owner_id = ?" if owner_id else ""
        params: list = [query, query, query, query]
        if owner_id:
            params.append(owner_id)
        params.append(limit)
        with sqlite_connect(self._db_path) as conn:
            rows = conn.execute(
                f"""SELECT {_CONCEPT_COLS} FROM concepts
                   WHERE (name LIKE '%' || ? || '%'
                      OR description LIKE '%' || ? || '%'
                      OR ? LIKE '%' || name || '%'
                      OR ? LIKE '%' || description || '%'){owner_clause}
                   ORDER BY name LIMIT ?""",
                params,
            ).fetchall()
        return [_concept_from_row(r) for r in rows]

    # ---- Relations ----
    def add_relation(self, rel: RelationEdge, owner_id: str = ""):
        rel.owner_id = owner_id or rel.owner_id or ""
        now = time.time()
        with sqlite_connect(self._db_path) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO relations(id, source_id, target_id, relation_type, description, created_at, evidence_chunk_id, evidence_quote, owner_id) VALUES(?,?,?,?,?,?,?,?,?)",
                (rel.id, rel.source_id, rel.target_id, rel.relation_type,
                 rel.description, now, rel.evidence_chunk_id, rel.evidence_quote,
                 rel.owner_id),
            )
            conn.commit()

    def add_relations_batch(self, relations: list[RelationEdge], owner_id: str = ""):
        now = time.time()
        for r in relations:
            r.owner_id = owner_id or r.owner_id or ""
        with sqlite_connect(self._db_path) as conn:
            conn.executemany(
                "INSERT OR REPLACE INTO relations(id, source_id, target_id, relation_type, description, created_at, evidence_chunk_id, evidence_quote, owner_id) VALUES(?,?,?,?,?,?,?,?,?)",
                [(r.id, r.source_id, r.target_id, r.relation_type, r.description,
                  now, r.evidence_chunk_id, r.evidence_quote, r.owner_id)
                 for r in relations],
            )
            conn.commit()

    def get_neighbors(self, concept_id: str, owner_id: str = "") -> list[dict]:
        """All concepts connected to this one, keeping edge direction.

        `direction` is "out" when this concept is the edge source, "in" when
        it is the target.  The previous UNION threw that away, which made
        "A is a prerequisite of B" indistinguishable from the reverse.
        """
        owner_clause = " AND r.owner_id = ?" if owner_id else ""
        params: list = [concept_id]
        if owner_id:
            params.append(owner_id)
        params.append(concept_id)
        if owner_id:
            params.append(owner_id)
        with sqlite_connect(self._db_path) as conn:
            rows = conn.execute(f"""
                SELECT r.relation_type, r.description, c.id, c.name, c.description,
                       c.category, 'out' AS direction, r.evidence_chunk_id
                FROM relations r JOIN concepts c ON r.target_id = c.id
                WHERE r.source_id = ?{owner_clause}
                UNION ALL
                SELECT r.relation_type, r.description, c.id, c.name, c.description,
                       c.category, 'in' AS direction, r.evidence_chunk_id
                FROM relations r JOIN concepts c ON r.source_id = c.id
                WHERE r.target_id = ?{owner_clause}
            """, params).fetchall()
        return [
            {
                "relation_type": r[0], "relation_desc": r[1],
                "concept_id": r[2], "concept_name": r[3],
                "description": r[4], "category": r[5],
                "direction": r[6], "evidence_chunk_id": r[7] or "",
            }
            for r in rows
        ]

    def get_neighbors_batch(
        self, concept_ids: list[str], *, chunk_size: int = 400,
        owner_id: str = "",
    ) -> dict[str, list[dict]]:
        """Batch version of `get_neighbors` — one query per id chunk.

        `get_neighbors` opens a fresh connection per concept, which turns a
        two-hop expansion into an N+1 when it runs on every query.  This walks
        the whole frontier at once and additionally carries the neighbour's own
        chunk anchors, so callers can map a hop to candidate chunks without a
        second round trip.

        View keys match `get_neighbors`, plus `source_chunk_id` and
        `related_chunk_ids` of the neighbour.
        """
        wanted = [cid for cid in dict.fromkeys(concept_ids) if cid]
        out: dict[str, list[dict]] = {cid: [] for cid in wanted}
        if not wanted:
            return out

        for start in range(0, len(wanted), chunk_size):
            batch = wanted[start:start + chunk_size]
            placeholders = ",".join("?" * len(batch))
            owner_clause = " AND r.owner_id = ?" if owner_id else ""
            params: list = batch + batch
            if owner_id:
                params.append(owner_id)
            with sqlite_connect(self._db_path) as conn:
                rows = conn.execute(f"""
                    SELECT r.source_id, r.target_id, r.relation_type, r.description,
                           r.evidence_chunk_id,
                           s.name, s.description, s.category, s.source_chunk_id, s.related_chunk_ids,
                           t.name, t.description, t.category, t.source_chunk_id, t.related_chunk_ids
                    FROM relations r
                    JOIN concepts s ON s.id = r.source_id
                    JOIN concepts t ON t.id = r.target_id
                    WHERE (r.source_id IN ({placeholders}) OR r.target_id IN ({placeholders})){owner_clause}
                """, params).fetchall()

            members = set(batch)
            for r in rows:
                src, tgt = r[0], r[1]
                common = {
                    "relation_type": r[2], "relation_desc": r[3] or "",
                    "evidence_chunk_id": r[4] or "",
                }
                if src in members:
                    out[src].append({
                        **common,
                        "concept_id": tgt, "concept_name": r[10],
                        "description": r[11], "category": r[12],
                        "source_chunk_id": r[13] or "",
                        "related_chunk_ids": r[14] or "",
                        "direction": "out",
                    })
                if tgt in members:
                    out[tgt].append({
                        **common,
                        "concept_id": src, "concept_name": r[5],
                        "description": r[6], "category": r[7],
                        "source_chunk_id": r[8] or "",
                        "related_chunk_ids": r[9] or "",
                        "direction": "in",
                    })
        return out

    def get_all_relations(self, owner_id: str = "") -> list[RelationEdge]:
        sql = f"SELECT {_RELATION_COLS} FROM relations"
        params: list = []
        if owner_id:
            sql += " WHERE owner_id = ?"
            params.append(owner_id)
        with sqlite_connect(self._db_path) as conn:
            rows = conn.execute(sql, params).fetchall()
        return [_relation_from_row(r) for r in rows]

    def get_concept_degrees(
        self, concept_ids: list[str], owner_id: str = "",
    ) -> dict[str, int]:
        """Incident relation count per concept (in + out)."""
        wanted = [cid for cid in dict.fromkeys(concept_ids) if cid]
        if not wanted:
            return {}
        degrees: dict[str, int] = {}
        with sqlite_connect(self._db_path) as conn:
            for start in range(0, len(wanted), 500):
                batch = wanted[start:start + 500]
                marks = ",".join("?" * len(batch))
                owner_clause = " AND owner_id = ?" if owner_id else ""
                params: list = batch + batch
                if owner_id:
                    params.append(owner_id)
                rows = conn.execute(
                    "SELECT cid, COUNT(*) FROM ("
                    f"  SELECT source_id AS cid FROM relations WHERE source_id IN ({marks}){owner_clause} "
                    "   UNION ALL "
                    f"  SELECT target_id AS cid FROM relations WHERE target_id IN ({marks}){owner_clause}"
                    ") GROUP BY cid",
                    params,
                ).fetchall()
                for cid, count in rows:
                    degrees[cid] = int(count)
        return degrees

    def remove_by_chapter(
        self, doc_filename: str, chapter_title: str, owner_id: str = "",
    ) -> int:
        """Remove concepts for a specific chapter (by source_chunk_id prefix).

        Chunk ids are built as ``<doc_filename><slug>_<i>``, where the slug
        comes from ``chunker._chapter_slug`` ("第6章 …" → ``_Ch6``,
        "8.1 …" → ``_Ch8001``). Reusing that function is what keeps this
        lookup in sync with how the ids were written; re-implementing the
        title → number mapping here silently missed section-numbered titles.

        Returns the number of concepts removed.
        """
        if not doc_filename:
            return 0
        from ..documents.chunker import _chapter_slug

        slug = _chapter_slug(chapter_title)
        if not slug:
            # Still drop mapping rows for a chapter the chunker could not slug
            # (mappings are written from vector-store metadata, not chunk ids).
            self.delete_concept_chapters_for_chapter(
                doc_filename, chapter_title, owner_id=owner_id,
            )
            return 0
        chunk_prefix = f"{doc_filename}{slug}_"
        owner_clause = " AND owner_id = ?" if owner_id else ""
        with sqlite_connect(self._db_path) as conn:
            id_params: list = [f"{chunk_prefix}%"]
            if owner_id:
                id_params.append(owner_id)
            ids = [r[0] for r in conn.execute(
                f"SELECT id FROM concepts WHERE source_chunk_id LIKE ?{owner_clause}",
                id_params,
            ).fetchall()]
            # Remove every mapping row that names this chapter, plus mapping
            # rows of concepts being deleted (they can be mentions elsewhere).
            conn.execute(
                "DELETE FROM concept_chapters "
                f"WHERE doc_filename = ? AND chapter_title = ?{owner_clause}",
                (doc_filename, chapter_title, owner_id) if owner_id
                else (doc_filename, chapter_title),
            )
            if not ids:
                conn.commit()
                return 0
            placeholders = ",".join("?" * len(ids))
            conn.execute(
                f"DELETE FROM concept_chapters WHERE concept_id IN ({placeholders})",
                ids,
            )
            conn.execute(f"DELETE FROM relations WHERE source_id IN ({placeholders}) OR target_id IN ({placeholders})", ids + ids)
            conn.execute(f"DELETE FROM concepts WHERE id IN ({placeholders})", ids)
            conn.commit()
            logger.info("KG: removed %d concepts for chapter '%s'", len(ids), chapter_title)
            return len(ids)

    def remove_by_doc(self, doc_filename: str, owner_id: str = "") -> int:
        """Remove all concepts and their relations for a given document.

        Returns the number of concepts removed.
        """
        if not doc_filename:
            return 0
        owner_clause = " AND owner_id = ?" if owner_id else ""
        with sqlite_connect(self._db_path) as conn:
            conn.execute(
                f"DELETE FROM concept_chapters WHERE doc_filename = ?{owner_clause}",
                (doc_filename, owner_id) if owner_id else (doc_filename,),
            )
            # Debug: show what doc_filenames exist
            existing = [r[0] for r in conn.execute(
                "SELECT DISTINCT doc_filename FROM concepts"
            ).fetchall()]
            logger.info("remove_by_doc: looking for '%s', existing in KG: %s",
                         doc_filename, existing[:10])
            # Find concept IDs to delete
            id_params: list = [doc_filename]
            if owner_id:
                id_params.append(owner_id)
            ids = [r[0] for r in conn.execute(
                f"SELECT id FROM concepts WHERE doc_filename = ?{owner_clause}",
                id_params,
            ).fetchall()]
            if not ids:
                conn.commit()
                logger.warning("remove_by_doc: no concepts found for '%s'", doc_filename)
                return 0
            placeholders = ",".join("?" * len(ids))
            conn.execute(
                f"DELETE FROM concept_chapters WHERE concept_id IN ({placeholders})",
                ids,
            )
            conn.execute(f"DELETE FROM relations WHERE source_id IN ({placeholders}) OR target_id IN ({placeholders})", ids + ids)
            conn.execute(f"DELETE FROM concepts WHERE id IN ({placeholders})", ids)
            conn.commit()
            logger.info("KG: removed %d concepts for '%s'", len(ids), doc_filename)
            return len(ids)

    def clear(self, owner_id: str = ""):
        """Clear all concepts, relations and chapter mappings.

        With ``owner_id`` only that tenant's rows are removed.
        """
        if owner_id:
            with sqlite_connect(self._db_path) as conn:
                conn.execute(
                    "DELETE FROM concept_chapters WHERE owner_id = ?", (owner_id,)
                )
                conn.execute("DELETE FROM relations WHERE owner_id = ?", (owner_id,))
                conn.execute("DELETE FROM concepts WHERE owner_id = ?", (owner_id,))
                conn.commit()
            return
        with sqlite_connect(self._db_path) as conn:
            conn.execute("DELETE FROM concept_chapters")
            conn.execute("DELETE FROM relations")
            conn.execute("DELETE FROM concepts")
            conn.commit()

    def search_concepts_by_docs(
        self, query: str, doc_filenames: set[str], limit: int = 10,
        owner_id: str = "",
    ) -> list:
        """Search concepts filtering by document filenames.

        Uses bidirectional LIKE matching (see search_concepts).
        """
        if not doc_filenames:
            return self.search_concepts(query, limit, owner_id=owner_id)

        with sqlite_connect(self._db_path) as conn:
            placeholders = ",".join("?" * len(doc_filenames))
            doc_list = list(doc_filenames)
            owner_clause = " AND owner_id = ?" if owner_id else ""
            sql = (
                f"SELECT {_CONCEPT_COLS} FROM concepts WHERE "
                f"(name LIKE '%' || ? || '%' OR description LIKE '%' || ? || '%' "
                f" OR ? LIKE '%' || name || '%' OR ? LIKE '%' || description || '%') "
                f"AND doc_filename IN ({placeholders}){owner_clause} ORDER BY name LIMIT ?"
            )
            params = [query, query, query, query] + doc_list
            if owner_id:
                params.append(owner_id)
            params.append(limit)
            rows = conn.execute(sql, params).fetchall()
        return [_concept_from_row(r) for r in rows]

    def get_doc_names(self, owner_id: str = "") -> list[str]:
        """Get unique document filenames in the graph."""
        sql = "SELECT DISTINCT doc_filename FROM concepts WHERE doc_filename != ''"
        params: list = []
        if owner_id:
            sql += " AND owner_id = ?"
            params.append(owner_id)
        with sqlite_connect(self._db_path) as conn:
            rows = conn.execute(sql, params).fetchall()
        return sorted([r[0] for r in rows])

    def stats_str(self) -> str:
        """Get stats as a formatted string."""
        s = self.stats()
        return f"??: {s['concepts']} | ??: {s['relations']}"

    def stats(self, owner_id: str = "") -> dict:
        where = " WHERE owner_id = ?" if owner_id else ""
        params = (owner_id,) if owner_id else ()
        with sqlite_connect(self._db_path) as conn:
            n_concepts = conn.execute(
                f"SELECT COUNT(*) FROM concepts{where}", params
            ).fetchone()[0]
            n_relations = conn.execute(
                f"SELECT COUNT(*) FROM relations{where}", params
            ).fetchone()[0]
            n_chapters = conn.execute(
                f"SELECT COUNT(*) FROM concept_chapters{where}", params
            ).fetchone()[0]
            cats = conn.execute(
                f"SELECT category, COUNT(*) FROM concepts{where} GROUP BY category",
                params,
            ).fetchall()
        return {
            "concepts": n_concepts,
            "relations": n_relations,
            "concept_chapters": n_chapters,
            "categories": {c[0]: c[1] for c in cats},
        }

    def link_cross_chapter(
        self,
        embedding_fn=None,
        similarity_threshold: float = 0.80,
        llm=None,
        chunk_texts: dict[str, str] | None = None,
        *,
        top_k: int = 5,
        max_pairs: int | None = None,
        persist: bool = True,
    ) -> dict:
        """Discover relations between concepts that no extraction window saw.

        This used to auto-link nodes sharing a name, which is what produced
        the 51 self-loops and 40% `related_to` edges.  It now requires an
        embedding neighbour + an LLM verdict + a verbatim quote, and it is
        never called on the import path — run `scripts/kg_cross_chapter.py`.

        Returns a stats dict (number of edges in `accepted`).
        """
        from .pairing import build_candidate_pairs, judge_pairs_with_llm

        stats = {"pairs": 0, "accepted": 0, "written": 0, "reason": ""}
        if embedding_fn is None or llm is None or not chunk_texts:
            stats["reason"] = "embedding_fn, llm and chunk_texts are all required"
            logger.warning("[cross-chapter] skipped: %s", stats["reason"])
            return stats

        concepts = self.get_all_concepts()
        if len(concepts) < 2:
            stats["reason"] = "fewer than 2 concepts"
            return stats

        existing = {(r.source_id, r.target_id) for r in self.get_all_relations()}
        pairs = build_candidate_pairs(
            concepts, embedding_fn, top_k=top_k,
            min_sim=similarity_threshold, max_pairs=max_pairs,
            exclude_ids=existing,
        )
        edges, judge_stats = judge_pairs_with_llm(pairs, llm, chunk_texts)
        stats.update(judge_stats)
        names = {c.id: c.name for c in concepts}
        for e in edges:
            logger.info(
                "[cross-chapter] %s -%s-> %s | %s",
                names.get(e.source_id, "?"), e.relation_type,
                names.get(e.target_id, "?"), e.evidence_quote,
            )
        if persist and edges:
            self.add_relations_batch(edges)
            stats["written"] = len(edges)
        return stats
