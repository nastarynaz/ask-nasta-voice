"""Synthesize Indonesian speech on the backend without provider credentials."""

import asyncio
import ctypes
from functools import lru_cache
import io
from pathlib import Path
import subprocess
import threading
import time
import wave

from .tts import TTSSynthesisError, normalize_text_for_speech

_ENGINE_LOCK = threading.Lock()
_SYNTH_CALLBACK = ctypes.CFUNCTYPE(
    ctypes.c_int, ctypes.POINTER(ctypes.c_short), ctypes.c_int, ctypes.c_void_p
)
_AUDIO_OUTPUT_SYNCHRONOUS = 2
_INITIALIZE_DONT_EXIT = 0x8000
_TEXT_UTF8 = 1
_POSITION_CHARACTER = 1
_RATE_PARAMETER = 1


@lru_cache(maxsize=1)
def _load_engine() -> tuple[ctypes.CDLL, int]:
    from espeakng_loader import get_data_path, get_library_path

    engine = ctypes.CDLL(get_library_path())
    engine.espeak_Initialize.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
    engine.espeak_SetVoiceByName.argtypes = [ctypes.c_char_p]
    engine.espeak_SetParameter.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int]
    engine.espeak_SetSynthCallback.argtypes = [ctypes.c_void_p]
    engine.espeak_SetSynthCallback.restype = None
    engine.espeak_Synth.argtypes = [
        ctypes.c_char_p, ctypes.c_size_t, ctypes.c_uint, ctypes.c_int,
        ctypes.c_uint, ctypes.c_uint, ctypes.c_void_p, ctypes.c_void_p,
    ]
    data_directory = str(Path(get_data_path()).parent).encode()
    rate = engine.espeak_Initialize(_AUDIO_OUTPUT_SYNCHRONOUS, 0, data_directory, _INITIALIZE_DONT_EXIT)
    if rate <= 0 or engine.espeak_SetVoiceByName(b"id") != 0:
        raise TTSSynthesisError("Mesin suara Indonesia belum tersedia.")
    engine.espeak_SetParameter(_RATE_PARAMETER, 155, 0)
    return engine, rate


class ESpeakTTS:
    model_name = "espeak-ng-id"
    media_type = "audio/mpeg"

    def __init__(self, ffmpeg_binary: str) -> None:
        self._ffmpeg_binary = ffmpeg_binary

    def _synthesize(self, text: str, timeout_seconds: float) -> bytes:
        content = normalize_text_for_speech(text.replace("\x00", " ")).encode("utf-8")
        if not content:
            raise TTSSynthesisError("Teks untuk audio kosong.", 400)

        pcm = bytearray()
        limit_reached = False
        # eSpeak uses process-wide state and invokes this callback synchronously.
        with _ENGINE_LOCK:
            engine, rate = _load_engine()
            max_bytes = rate * 2 * 240

            @_SYNTH_CALLBACK
            def capture(samples, count, _events):
                nonlocal limit_reached
                if samples and count > 0:
                    if len(pcm) + count * 2 > max_bytes:
                        limit_reached = True
                        return 1
                    pcm.extend(ctypes.string_at(samples, count * 2))
                return 0

            engine.espeak_SetSynthCallback(ctypes.cast(capture, ctypes.c_void_p))
            try:
                status = engine.espeak_Synth(
                    content, len(content) + 1, 0, _POSITION_CHARACTER, 0, _TEXT_UTF8, None, None
                )
            finally:
                engine.espeak_SetSynthCallback(None)

        if status != 0 or not pcm or limit_reached:
            raise TTSSynthesisError("Mesin suara gagal menyelesaikan audio.")
        wav_buffer = io.BytesIO()
        with wave.open(wav_buffer, "wb") as wav:
            wav.setparams((1, 2, rate, 0, "NONE", "not compressed"))
            wav.writeframes(pcm)
        encoded = subprocess.run(
            [self._ffmpeg_binary, "-nostdin", "-loglevel", "error", "-f", "wav", "-i", "pipe:0",
             "-codec:a", "libmp3lame", "-b:a", "48k", "-f", "mp3", "pipe:1"],
            input=wav_buffer.getvalue(), capture_output=True, check=True, timeout=timeout_seconds,
        )
        if not encoded.stdout:
            raise TTSSynthesisError("Mesin suara tidak mengembalikan audio.")
        return encoded.stdout

    async def synthesize(self, text: str, timeout_seconds: float) -> tuple[bytes, float]:
        started = time.perf_counter()
        try:
            audio = await asyncio.wait_for(
                asyncio.to_thread(self._synthesize, text, timeout_seconds), timeout_seconds
            )
        except (TimeoutError, subprocess.TimeoutExpired) as exc:
            raise TTSSynthesisError("Sintesis audio melebihi batas waktu.", 504) from exc
        except TTSSynthesisError:
            raise
        except (ImportError, OSError, RuntimeError, subprocess.CalledProcessError) as exc:
            raise TTSSynthesisError("Mesin suara sedang tidak dapat digunakan.") from exc
        return audio, (time.perf_counter() - started) * 1000
