"""Local Indonesian Speech-to-Text service backed by faster-whisper."""

from __future__ import annotations

import asyncio
from pathlib import Path
import threading
import time
from typing import TYPE_CHECKING
import wave

if TYPE_CHECKING:
    from faster_whisper import WhisperModel
    import numpy as np

DOMAIN_INITIAL_PROMPT = (
    "Pertanyaan portofolio Muhammad Khoirunas Nasta dalam bahasa Indonesia: "
    "Kapanin, T-Learner, scikit-learn, Drowsiness Detection, Keras, OpenCV, Flask, "
    "Alberta Wildfire, PCA, TIBA Protocol, Monad, Equiptrack, FoodSave, ITGC, COBIT 2019, UGM."
)


class STTTimeoutError(TimeoutError):
    """Raised when local speech transcription exceeds the configured timeout."""


class STTProviderError(RuntimeError):
    """Raised when an external transcription provider fails."""

    def __init__(self, message: str, status_code: int = 503) -> None:
        super().__init__(message)
        self.status_code = status_code


class LocalWhisperSTT:
    """Thread-safe lazy-loaded faster-whisper wrapper."""

    def __init__(
        self,
        model_size: str = "base",
        device: str = "cpu",
        compute_type: str = "int8",
        cache_dir: str | Path | None = None,
    ) -> None:
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self.cache_dir = str(cache_dir) if cache_dir else None
        self._model: WhisperModel | None = None
        self._lock = threading.Lock()

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def model_name(self) -> str:
        return f"faster-whisper-{self.model_size}"

    def _get_model(self) -> WhisperModel:
        with self._lock:
            if self._model is None:
                from faster_whisper import WhisperModel

                if self.cache_dir:
                    Path(self.cache_dir).mkdir(parents=True, exist_ok=True)
                self._model = WhisperModel(
                    self.model_size,
                    device=self.device,
                    compute_type=self.compute_type,
                    download_root=self.cache_dir,
                )
            return self._model

    def preload(self) -> None:
        """Download and load model into memory during startup."""
        self._get_model()

    def _load_wav_float32(self, wav_path: Path) -> np.ndarray:
        """Read 16kHz mono 16-bit PCM WAV directly into float32 numpy array, avoiding PyAV version quirks."""
        import numpy as np

        with wave.open(str(wav_path), "rb") as wf:
            frames = wf.readframes(wf.getnframes())
        return np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0

    def _transcribe_sync(self, audio_array: np.ndarray) -> tuple[str, float]:
        model = self._get_model()
        t0 = time.perf_counter()
        segments, _info = model.transcribe(
            audio_array,
            language="id",
            task="transcribe",
            beam_size=3,
            vad_filter=True,
            initial_prompt=DOMAIN_INITIAL_PROMPT,
        )
        transcript = " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return transcript, elapsed_ms

    async def transcribe(self, wav_path: Path, timeout_seconds: float = 45.0) -> tuple[str, float]:
        """Bound the request wait while the native inference thread finishes independently."""
        audio = self._load_wav_float32(wav_path)
        try:
            return await asyncio.wait_for(
                asyncio.to_thread(self._transcribe_sync, audio),
                timeout=timeout_seconds,
            )
        except asyncio.TimeoutError as exc:
            raise STTTimeoutError("Proses transkripsi suara melebihi batas waktu.") from exc
