from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql://postgres:postgres@db:5432/clinics"
    redis_url: str = "redis://redis:6379/0"

    gemini_api_key: str = ""
    gemini_chat_model: str = "gemini-3.5-flash-lite"
    gemini_embed_model: str = "gemini-embedding-001"
    embedding_dim: int = 768

    clinics_sync_url: str = "https://www.placidway.com/ai_tools/matching/clinics_content.php"
    clinics_sync_api_key: str = ""
    clinics_sync_per_page: int = 400

    weights_api_url: str = "https://www.placidway.com/ai_tools/matching/weightage.php"
    weights_cache_ttl_seconds: int = 60

    treatments_api_url: str = "https://www.placidway.com/ai_tools/api/all_treatments.php"
    treatments_cache_ttl_seconds: int = 3600

    match_cache_ttl_seconds: int = 900
    match_candidate_limit: int = 100
    rank_llm_max_candidates: int = 100
    llm_stage_timeout_seconds: float = 15.0


settings = Settings()