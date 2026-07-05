"""
Configuration settings for PriceSense
"""
from pydantic_settings import BaseSettings, SettingsConfigDict
from typing import Optional


class Settings(BaseSettings):
    """Application settings loaded from environment variables"""

    # Pydantic v2 settings configuration. `env_file` is set dynamically below
    # after a runtime search across likely locations.
    model_config = SettingsConfigDict(
        env_file=None,
        case_sensitive=False,
        extra="ignore",
    )

    # API Keys
    google_api_key: Optional[str] = None  # Only required for Agent 4 (Explainer)
    openai_api_key: Optional[str] = None

    # Qdrant Configuration
    qdrant_host: str = "localhost"
    qdrant_port: int = 6333
    qdrant_grpc_port: int = 6334
    qdrant_collection_products: str = "products"
    qdrant_collection_users: str = "users"
    qdrant_collection_financial_kb: str = "financial_kb"
    qdrant_collection_transactions: str = "transactions"

    # Redis Configuration
    redis_host: str = "localhost"
    redis_port: int = 6379
    redis_db: int = 0
    redis_password: Optional[str] = None
    redis_cache_ttl: int = 3600  # 1 hour

    # Qdrant API key (set when running Qdrant with --service.api-key)
    qdrant_api_key: Optional[str] = None

    # Embedding Configuration
    embedding_model: str = "openai/clip-vit-base-patch32"
    embedding_dimension: int = 512
    chunk_size: int = 512

    # LLM Configuration
    # DO NOT use gemini-1.5-* models — not supported for this API key
    llm_model: str = "gemini-2.5-flash"
    llm_temperature: float = 0.7
    llm_max_tokens: int = 500

    # Routing Configuration
    complexity_threshold_fast: float = 0.3
    complexity_threshold_smart: float = 0.7

    # Thompson Sampling
    thompson_alpha_init: float = 1.0
    thompson_beta_init: float = 1.0

    # Signal Weights
    signal_weight_view: float = 0.1
    signal_weight_click: float = 0.3
    signal_weight_add_to_cart: float = 0.7
    signal_weight_purchase: float = 1.0
    signal_weight_skip: float = -0.3
    signal_weight_remove_from_cart: float = -0.5
    signal_weight_return: float = -1.0

    # K-Means Configuration
    kmeans_n_clusters: int = 10

    # Search Configuration
    search_top_k: int = 50
    final_recommendations: int = 10
    alternatives_per_product: int = 3

    # Financial Rules
    dti_threshold: float = 0.43  # 43%
    pti_threshold: float = 0.15  # 15%
    disposable_income_ratio: float = 0.30  # 30%
    emergency_fund_months_min: int = 3
    emergency_fund_months_max: int = 6
    credit_score_threshold: int = 650

    # RAGAS Targets
    ragas_context_precision_target: float = 0.85
    ragas_context_recall_target: float = 0.80
    ragas_faithfulness_target: float = 0.90
    ragas_answer_relevancy_target: float = 0.85

    # Performance
    backend_host: str = "0.0.0.0"
    backend_port: int = 8000
    backend_url: Optional[str] = None

    # CORS — comma-separated origins, e.g. "http://localhost:3000,https://app.example.com".
    # Wildcard "*" is allowed only when credentials are disabled (CORS spec).
    cors_origins: str = "http://localhost:3000,http://127.0.0.1:3000"
    cors_allow_credentials: bool = True

    # Request limits (security)
    max_request_body_bytes: int = 10 * 1024 * 1024  # 10 MB — covers image uploads
    rate_limit_per_minute: int = 60                 # per-IP, per-endpoint
    rate_limit_enabled: bool = True
    # Multi-worker safe Redis rate limiter (preferred when Redis is available).
    # Falls back to the in-memory sliding window if Redis can't be reached.
    rate_limit_backend: str = "redis"  # "redis" | "memory"

    # Observability
    log_format: str = "text"            # "text" | "json"
    log_level: str = "INFO"
    metrics_enabled: bool = True
    sentry_dsn: Optional[str] = None
    sentry_env: str = "development"

    @property
    def cors_origin_list(self) -> list:
        raw = (self.cors_origins or "").strip()
        if raw == "*":
            return ["*"]
        return [o.strip() for o in raw.split(",") if o.strip()]

    @property
    def signal_weights(self) -> dict:
        """
        Get all signal weights as a dictionary.

        Returns:
            Dictionary mapping action name to weight value
        """
        return {
            "view": self.signal_weight_view,
            "click": self.signal_weight_click,
            "add_to_cart": self.signal_weight_add_to_cart,
            "purchase": self.signal_weight_purchase,
            "skip": self.signal_weight_skip,
            "remove_from_cart": self.signal_weight_remove_from_cart,
            "return": self.signal_weight_return,
        }

# Global settings instance
# Try to find .env file in multiple locations
import os
from pathlib import Path

def _find_env_file():
    """Find .env file in project root"""
    # Try current directory
    if Path(".env").exists():
        return ".env"

    # Try parent directory (when running from backend/)
    if Path("../.env").exists():
        return "../.env"

    # Try project root (when running from backend/scripts/)
    backend_dir = Path(__file__).parent.parent
    root_env = backend_dir.parent / ".env"
    if root_env.exists():
        return str(root_env)

    return None

_env_file = _find_env_file()
if _env_file:
    Settings.model_config['env_file'] = _env_file

settings = Settings()
