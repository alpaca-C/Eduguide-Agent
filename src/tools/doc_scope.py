# Document scope resolution — decide which textbooks a query may search.
#
# The retrieval layer has always accepted ``filter_docs`` (a hard set of
# filenames), but until now only the API could populate it.  This module turns
# three weaker signals into that hard set:
#
#   1. explicit UI selection   — authoritative, never widened
#   2. Router ``target_docs``  — LLM intent, validated against the catalog
#   3. book names in the question — deterministic fallback
#
# Matching is deliberately conservative: exact filename / stem first, then a
# substring match on names of at least two characters.  Nothing here touches
# Chroma or BM25; it only maps names the user or LLM mentioned onto filenames
# that actually exist in the catalog.

from __future__ import annotations

import logging
import os
import re
import unicodedata
from dataclasses import dataclass

logger = logging.getLogger(__name__)

# Prompt budgets.  The catalog is injected once per request, not per tool
# call; fifty short filenames is a few hundred tokens, while a large library
# would otherwise crowd out the actual question.
MAX_PROMPT_DOCS = 50


@dataclass(frozen=True)
class DocScope:
    """Resolved search scope for one request.

    ``docs`` is ``None`` when the whole catalog should be searched.  ``source``
    is one of ``explicit`` / ``router`` / ``question`` / ``all`` so logs and
    tests can see why a scope was chosen.  ``rejected`` keeps names that were
    suggested but did not match any indexed document.
    """

    docs: set[str] | None
    source: str
    rejected: tuple[str, ...] = ()


def normalize_doc_name(value: str) -> str:
    """Case-, width-, and whitespace-insensitive form used for matching."""
    text = unicodedata.normalize("NFKC", str(value or ""))
    return re.sub(r"\s+", "", text.casefold())


def doc_stem(value: str) -> str:
    """``电磁学.pdf`` → ``电磁学``; also strips directories."""
    base = os.path.basename(str(value or "").strip())
    stem, ext = os.path.splitext(base)
    return stem if ext else base


def _name_keys(value: str) -> list[str]:
    """Both the full name and the extension-free stem, normalized."""
    keys: list[str] = []
    for candidate in (str(value or ""), doc_stem(value)):
        key = normalize_doc_name(candidate)
        if key and key not in keys:
            keys.append(key)
    return keys


def _clean_names(values) -> list[str]:
    """Accept str / list / set / None and return non-empty unique strings."""
    if values is None:
        return []
    if isinstance(values, str):
        values = [values]
    out: list[str] = []
    for value in values:
        if value is None:
            continue
        text = str(value).strip()
        if text and text not in out:
            out.append(text)
    return out


def build_doc_catalog(owner_id: str = "") -> list[str]:
    """Return this owner's indexed filenames, sorted.

    The vector store and knowledge graph are the source of truth; if neither
    is initialized yet (startup, unit tests), this is an empty list rather
    than an exception.
    """
    try:
        from .rag_search import get_doc_names
        return sorted({
            name for name in (get_doc_names(owner_id=owner_id) or []) if name
        })
    except Exception as e:  # pragma: no cover - defensive, init-order dependent
        logger.debug("doc_scope: cannot build catalog: %s", e)
        return []


def match_doc_names(candidates, catalog: list[str]) -> list[str]:
    """Map suggested names onto real catalog entries, preserving catalog order.

    Exact full-name or stem matches win; if none exist for a candidate, a
    substring match (minimum two characters) is accepted.  This lets
    ``电磁学教材`` resolve to ``电磁学.pdf`` without letting a one-character
    name match half the library.
    """
    names = _clean_names(candidates)
    if not names or not catalog:
        return []

    catalog_keys = [(doc, _name_keys(doc)) for doc in catalog]
    matched: set[str] = set()

    for candidate in names:
        candidate_keys = _name_keys(candidate)
        exact = {
            doc
            for doc, keys in catalog_keys
            if any(ck == dk for ck in candidate_keys for dk in keys)
        }
        if exact:
            matched.update(exact)
            continue

        for doc, keys in catalog_keys:
            if any(
                len(ck) >= 2 and len(dk) >= 2 and (ck in dk or dk in ck)
                for ck in candidate_keys
                for dk in keys
            ):
                matched.add(doc)

    return [doc for doc in catalog if doc in matched]


def find_docs_in_question(question: str, catalog: list[str]) -> list[str]:
    """Find book names that appear verbatim in the question.

    Only the filename and its stem are checked; titles that live only in
    chapter metadata are left to the Router's ``target_docs`` signal.
    """
    question_key = normalize_doc_name(question)
    if not question_key:
        return []

    matches: list[str] = []
    for doc in catalog:
        keys = _name_keys(doc)
        if any(len(key) >= 2 and key in question_key for key in keys):
            matches.append(doc)
    return matches


def resolve_doc_scope(
    question: str,
    explicit_docs,
    target_docs,
    catalog: list[str],
) -> DocScope:
    """Resolve one request's search scope.

    Precedence is explicit UI selection → Router target_docs → names found in
    the question → whole catalog.  An explicit selection is returned as-is:
    the LLM must never be able to widen a user's hard filter.
    """
    explicit = set(_clean_names(explicit_docs))
    if explicit:
        return DocScope(explicit, "explicit")

    candidates = _clean_names(target_docs)
    matched = match_doc_names(candidates, catalog)
    if matched:
        return DocScope(set(matched), "router")

    rejected = tuple(
        name for name in candidates
        if not match_doc_names([name], catalog)
    )

    from_question = find_docs_in_question(question, catalog)
    if from_question:
        return DocScope(set(from_question), "question", rejected)

    return DocScope(None, "all", rejected)


# Phrases that refer to books without naming them ("这两本书").  Only these
# need a clarification round; a question that names a book can be resolved
# lexically, and an explicit UI selection already answered the question.
_REFERENTIAL_BOOK_RE = re.compile(
    r"这两本书|那两本书|这几本书|那几本书|这些书|那些书"
    r"|这两本教材|这几本教材|这些教材|那些教材"
    r"|上面(两|几)本|上述教材|相关教材|多本教材|几本教材"
)

MAX_CLARIFY_CANDIDATES = 12


def doc_clarification_candidates(
    question: str, explicit_docs, catalog: list[str],
) -> list[str]:
    """Books to offer the user when the question refers to books vaguely.

    Returns ``[]`` when no clarification is needed.  The check is purely
    lexical so it costs no LLM call and cannot hallucinate a book.
    """
    if _clean_names(explicit_docs):
        return []

    names = [doc for doc in (catalog or []) if doc]
    if len(names) < 2:
        return []
    if not _REFERENTIAL_BOOK_RE.search(str(question or "")):
        return []
    if find_docs_in_question(question, names):
        return []
    return names[:MAX_CLARIFY_CANDIDATES]


def resolve_book_filter(books, filter_docs, catalog: list[str]):
    """Narrow a tool call's ``books`` argument inside an existing hard filter.

    Returns ``(scope, rejected)``.  ``scope`` is ``None`` when no filter should
    be applied.  Invalid book names are reported so the caller can log them;
    they never become a Chroma ``where`` clause on their own.

    If the caller already has an explicit ``filter_docs`` and ``books`` names
    something outside it, the explicit filter wins.  A tool call may narrow a
    user's selection, never broaden it.
    """
    existing = {str(doc) for doc in (filter_docs or []) if doc}
    requested = _clean_names(books)
    if not requested:
        return (existing or None), ()

    matched = match_doc_names(requested, catalog)
    if not matched:
        return (existing or None), tuple(requested)

    selected = set(matched)
    rejected = tuple(
        name for name in requested
        if not match_doc_names([name], catalog)
    )
    if existing:
        narrowed = selected & existing
        if narrowed:
            outside = tuple(
                name for name in requested
                if not (set(match_doc_names([name], catalog)) & existing)
            )
            return narrowed, outside
        # Books are valid but outside the user's hard filter — the filter wins.
        return existing, tuple(requested)

    return selected, rejected


def format_doc_catalog(catalog: list[str], max_docs: int = MAX_PROMPT_DOCS) -> str:
    """Render the catalog block used by Router / Executor prompts."""
    names = [name for name in (catalog or []) if name]
    if not names:
        return "（暂无已索引教材）"

    listed = names[:max_docs]
    lines = [f"- {name}" for name in listed]
    if len(names) > max_docs:
        lines.append(f"- （另有 {len(names) - max_docs} 本未列出）")
    return "\n".join(lines)
