"""Vercel entry point for the API-backed portfolio demo."""

import os
from pathlib import Path

from fastapi.staticfiles import StaticFiles
from imageio_ffmpeg import get_ffmpeg_exe

os.environ.setdefault("STT_PROVIDER", "groq")
os.environ.setdefault("LLM_PROVIDER", "groq")
os.environ.setdefault("TTS_PROVIDER", "azure")
os.environ.setdefault("MAX_AUDIO_BYTES", str(4 * 1024 * 1024))
os.environ.setdefault("FFMPEG_BINARY", get_ffmpeg_exe())
os.environ.setdefault("LLM_TIMEOUT_SECONDS", "40")
os.environ.setdefault("WHISPER_TIMEOUT_SECONDS", "35")

from backend.app.main import app

app.mount("/", StaticFiles(directory=Path(__file__).parent / "frontend" / "dist", html=True, check_dir=False))
