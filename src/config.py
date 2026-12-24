# Configuration — Document QA System
#
# Based on pydantic-settings BaseSettings:
#   - Auto-reads from .env file
#   - Auto-converts types (str → int, str → float, etc.)
#   - Field defaults serve as fallback values
#
# Usage:
#   config = Configuration()                 # reads .env + os.environ
#   config = Configuration(llm_model_id="x") # kwargs override env
#   config = Configuration.from_env(...)     # backward-compat alias

from __future__ import annotations

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Configuration(BaseSettings):
    """Document QA System configuration — auto-loaded from .env + environment."""

    # NOTE: env_file is deliberately NOT set here. The project entry point
    # (main.py) calls load_dotenv() which loads .env into os.environ.
    # BaseSettings reads os.environ by default — this keeps .env loading
    # explicit and test-friendly (tests control env vars, not the file).
    model_config = SettingsConfigDict(
        extra="ignore",  # ignore unknown env vars instead of erroring
    )

    # ── LLM ──────────────────────────────────────────────────────────
    llm_model_id: str = Field(default="deepseek-chat")
    llm_api_key: str = Field(default="sk-placeholder")
    llm_base_url: str = Field(default="https://api.deepseek.com")
    llm_temperature: float = Field(default=0.0)
    llm_max_tokens: int = Field(default=6000)

    # Hard per-request ceilings (0 = unlimited).  A chapter-overview request
    # can fan out into 13+ summaries; a calculating request can run 3 rounds.
    # These bound the worst case while still letting a normal Q&A through.
    max_llm_calls_per_request: int = Field(default=30)
    max_tokens_per_request: int = Field(default=80000)

    # Chapter detection models (fall back to llm_model_id when empty)
    llm_chapter_detect_model: str = Field(default="")
    llm_chapter_review_model: str = Field(default="")
    chapter_detect_timeout: int = Field(default=60)

    # Vision model for image-based PDF TOC detection
    llm_vision_model: str = Field(default="")
    llm_vision_base_url: str = Field(default="")
    llm_vision_api_key: str = Field(default="")

    # ── Document processing ──────────────────────────────────────────
    chunk_size: int = Field(default=800)
    chunk_overlap: int = Field(default=150)
    extract_batch_size: int = Field(default=25)
    extract_chunk_max_chars: int = Field(default=1200)
    extract_max_concepts_per_batch: int = Field(default=30)

    # ── Concurrency ──────────────────────────────────────────────────
    extract_concurrency: int = Field(default=3)
    chapter_detect_concurrency: int = Field(default=3)

    # ── Storage ──────────────────────────────────────────────────────
    memory_db_path: str = Field(default="")

    # ── Authentication / tenancy ─────────────────────────────────────
    # Local username/password auth with an HttpOnly session cookie. The
    # first registered user becomes admin; public registration is closed
    # by default after that.
    auth_enabled: bool = Field(default=True)
    auth_db_path: str = Field(default="")
    auth_cookie_name: str = Field(default="ra_session")
    auth_cookie_secure: bool = Field(default=False)
    auth_session_ttl_days: int = Field(default=7)
    auth_allow_registration: bool = Field(default=False)
    # Optional first-boot bootstrap; remove the env vars after it runs.
    auth_bootstrap_username: str = Field(default="")
    auth_bootstrap_password: str = Field(default="")

    # Browser origins allowed to call the API with credentials. A wildcard
    # is intentionally NOT supported together with cookies.
    cors_allow_origins: str = Field(
        default=(
            "http://localhost:7860,http://127.0.0.1:7860,"
            "http://localhost:5173,http://127.0.0.1:5173"
        )
    )

    # ── Episodic memory retention ────────────────────────────────────
    # Experiences older than this disappear from recall and are lazily
    # purged from SQLite + Chroma. 0 = keep forever.
    episode_ttl_days: int = Field(default=180)
    episode_purge_interval_hours: int = Field(default=24)
    # Explicit switch for environments without the embedding model.
    episodic_enable_chroma: bool = Field(default=True)

    # Local embedding model for episodic vectors. Falls back to
    # EMBEDDING_MODEL_PATH / BGE_M3_MODEL_PATH, then the HF model ID.
    embedding_model_path: str = Field(default="")
    bge_m3_model_path: str = Field(default="")

    # ── Chat attachments (session-scoped working memory) ─────────────
    # Files uploaded from the QA composer live only in the current session;
    # nothing here is indexed into ChromaDB / KG / episodic memory.
    chat_attachment_max_mb: int = Field(default=10)
    chat_attachment_max_files: int = Field(default=5)
    chat_attachment_context_chars: int = Field(default=8000)
    # Session-local retrieval over attachment page chunks (no embeddings).
    chat_attachment_chunk_chars: int = Field(default=800)
    chat_attachment_top_k: int = Field(default=6)
    chat_attachment_visual_max_pages: int = Field(default=3)

    # ── Context Builder (GSSC pipeline) ──────────────────────────────
    context_token_budget: int = Field(default=3000)
    context_hard_limit: int = Field(default=4000)
    context_relevance_weight: float = Field(default=0.6)
    context_recency_weight: float = Field(default=0.4)
    context_min_score: float = Field(default=0.10)

    # ── Monitoring ───────────────────────────────────────────────────
    monitoring_enabled: bool = Field(default=True)

    @classmethod
    def from_env(cls, **overrides) -> "Configuration":
        """
        Backward-compatible constructor.

        Previously this method manually parsed os.environ; now it delegates
        to pydantic-settings BaseSettings which auto-reads .env + os.environ
        and auto-converts types.
        """
        return cls(**overrides)
