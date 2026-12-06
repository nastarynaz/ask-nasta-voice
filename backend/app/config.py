"""Application configuration loaded from environment variables."""

from functools import lru_cache
from pathlib import Path
from typing import Literal
from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Runtime settings for Ask Nasta Voice backend."""

    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "Ask Nasta Voice API"
    cors_origins: str = "http://localhost:3000,http://localhost:5173,http://127.0.0.1:3000,http://127.0.0.1:5173"
    portfolio_data_path: str = str(BASE_DIR / "data" / "portfolio_sources.json")

    # Audio & upload guardrails
    max_audio_bytes: int = 10 * 1024 * 1024  # 10 MB
    max_audio_seconds: float = 45.0
    min_audio_seconds: float = 0.25
    silence_rms_threshold: float = 120.0  # 16-bit PCM RMS below this is treated as empty/silent
    ffmpeg_binary: str = "ffmpeg"

    # Speech-to-text (faster-whisper local)
    whisper_model: str = "base"
    whisper_device: str = "cpu"
    whisper_compute_type: str = "int8"
    whisper_timeout_seconds: float = 45.0
    whisper_cache_dir: str = str(BASE_DIR / ".cache" / "whisper")
    stt_provider: Literal["local", "groq"] = "local"
    groq_api_key: str = ""
    groq_stt_model: str = "whisper-large-v3-turbo"
    groq_llm_model: str = "openai/gpt-oss-20b"

    # Retrieval
    retrieval_top_k: int = 3
    retrieval_min_score: float = 0.25

    # LLM provider ('ollama' local default, or 'openai_compatible')
    llm_provider: str = "ollama"
    ollama_base_url: str = "http://ollama:11434"
    ollama_model: str = "qwen2.5:1.5b"
    llm_timeout_seconds: float = 120.0

    openai_base_url: str = "https://api.openai.com/v1"
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"

    # Text-to-speech (Piper local)
    tts_enabled: bool = True
    piper_model_name: str = "id_ID-news_tts-medium"
    piper_cache_dir: str = str(BASE_DIR / ".cache" / "piper")
    tts_timeout_seconds: float = 25.0
    tts_provider: Literal["local", "azure", "auto"] = "local"
    azure_speech_key: str = ""
    azure_speech_region: str = ""
    azure_speech_voice: str = "id-ID-GadisNeural"

    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()
