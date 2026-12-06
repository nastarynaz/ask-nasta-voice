"""Local Indonesian Text-to-Speech via Piper TTS and Indonesian spoken-text normalization."""

from __future__ import annotations

import asyncio
import io
from pathlib import Path
import re
import tempfile
import threading
import time
import urllib.request
import wave

ONES = ["", "satu", "dua", "tiga", "empat", "lima", "enam", "tujuh", "delapan", "sembilan"]

ACRONYM_MAP = {
    "PCA": "pe ce a",
    "STT": "es te te",
    "TTS": "te te es",
    "LLM": "el el em",
    "RAG": "er a ge",
    "API": "a pe i",
    "UI": "yu ai",
    "UX": "yu eks",
    "UGM": "u ge em",
    "ITGC": "i te ge ce",
    "IT": "i te",
    "AI": "e ai",
    "ML": "em el",
    "CV": "si vi",
    "QR": "kyu ar",
    "IPS": "i pe es",
    "MAE": "em a e",
    "WAPE": "wape",
    "COBIT": "kobit",
    "ICoFR": "i ko ef er",
    "PCAOB": "pe ce a o be",
    "BPM": "be pe em",
    "RCM": "er ce em",
    "JSON": "jeson",
    "CSV": "ce es ve",
    "SQL": "es kyu el",
    "CRUD": "krad",
    "OpenCV": "open si vi",
    "T-Learner": "ti lerner",
    "scikit-learn": "saikit lern",
    "Keras": "keras",
    "Flask": "flask",
    "Supabase": "supabes",
    "Next.js": "nekst je es",
    "React": "riek",
    "TypeScript": "taipskrip",
    "Docker": "doker",
}


class TTSSynthesisError(RuntimeError):
    """Raised when local Piper TTS synthesis fails or times out."""

    def __init__(self, message: str, status_code: int = 503) -> None:
        super().__init__(message)
        self.status_code = status_code


def int_to_indonesian(n: int) -> str:
    """Convert non-negative integers up to billions into natural Indonesian words."""
    if n < 0:
        return f"minus {int_to_indonesian(-n)}"
    if n == 0:
        return "nol"
    if n < 10:
        return ONES[n]
    if n == 10:
        return "sepuluh"
    if n == 11:
        return "sebelas"
    if n < 20:
        return f"{ONES[n - 10]} belas"
    if n < 100:
        tens, rem = divmod(n, 10)
        return f"{ONES[tens]} puluh" + (f" {ONES[rem]}" if rem else "")
    if n < 200:
        rem = n - 100
        return "seratus" + (f" {int_to_indonesian(rem)}" if rem else "")
    if n < 1000:
        hundreds, rem = divmod(n, 100)
        return f"{ONES[hundreds]} ratus" + (f" {int_to_indonesian(rem)}" if rem else "")
    if n < 2000:
        rem = n - 1000
        return "seribu" + (f" {int_to_indonesian(rem)}" if rem else "")
    if n < 1_000_000:
        thousands, rem = divmod(n, 1000)
        return f"{int_to_indonesian(thousands)} ribu" + (f" {int_to_indonesian(rem)}" if rem else "")
    if n < 1_000_000_000:
        millions, rem = divmod(n, 1_000_000)
        return f"{int_to_indonesian(millions)} juta" + (f" {int_to_indonesian(rem)}" if rem else "")
    billions, rem = divmod(n, 1_000_000_000)
    return f"{int_to_indonesian(billions)} miliar" + (f" {int_to_indonesian(rem)}" if rem else "")


def _digits_to_words(digit_str: str) -> str:
    word_map = {
        "0": "nol", "1": "satu", "2": "dua", "3": "tiga", "4": "empat",
        "5": "lima", "6": "enam", "7": "tujuh", "8": "delapan", "9": "sembilan",
    }
    return " ".join(word_map[d] for d in digit_str)


def _format_number_match(match: re.Match[str]) -> str:
    sign_prefix = ""
    raw = match.group("num")
    has_plus = match.group("plus") == "+"
    has_pct = match.group("pct") == "%"

    if raw.startswith("-"):
        sign_prefix = "minus "
        raw = raw[1:]
    elif raw.startswith("+"):
        sign_prefix = "plus "
        raw = raw[1:]

    # Distinguish Indonesian thousands separators (e.g., 25.321 or 10.000) from decimals (81,02 or 3.07)
    if "," in raw:
        int_part, dec_part = raw.split(",", 1)
        int_clean = int_part.replace(".", "")
        spoken = f"{int_to_indonesian(int(int_clean))} koma {_digits_to_words(dec_part)}"
    elif re.fullmatch(r"\d{1,3}(\.\d{3})+", raw):
        int_clean = raw.replace(".", "")
        spoken = int_to_indonesian(int(int_clean))
    elif "." in raw:
        int_part, dec_part = raw.split(".", 1)
        spoken = f"{int_to_indonesian(int(int_part))} koma {_digits_to_words(dec_part)}"
    else:
        spoken = int_to_indonesian(int(raw))

    suffix = ""
    if has_plus:
        suffix += " lebih"
    if has_pct:
        suffix += " persen"
    return f"{sign_prefix}{spoken}{suffix}"


def normalize_text_for_speech(text: str) -> str:
    """Convert display answer text into natural Indonesian phrasing for Piper TTS without mutating UI text."""
    # Remove bracketed source IDs like [kapanin] or [alberta-wildfire]
    spoken = re.sub(r"\s*\[[a-z0-9][a-z0-9_-]{1,50}\]", "", text)
    # Remove markdown formatting markers
    spoken = re.sub(r"[*_`#]", "", spoken)

    # Verbalize common comparison operators before number expansion
    spoken = spoken.replace("≥", " minimal ").replace(">=", " minimal ")
    spoken = spoken.replace("≤", " maksimal ").replace("<=", " maksimal ")
    spoken = re.sub(r"(?<=\w)/(?=\w)", " atau ", spoken)

    # Expand numbers, Indonesian thousands, decimals, and percentages
    number_pattern = re.compile(
        r"(?P<num>[+-]?[0-9]{1,3}(?:\.[0-9]{3})+(?:,[0-9]+)?|[+-]?[0-9]+(?:[,.][0-9]+)?)(?P<plus>\+)?(?P<pct>%)?"
    )
    spoken = number_pattern.sub(_format_number_match, spoken)

    # Replace technical acronyms & brand terms for clear Indonesian TTS pronunciation
    for term in sorted(ACRONYM_MAP, key=len, reverse=True):
        replacement = ACRONYM_MAP[term]
        spoken = re.sub(rf"\b{re.escape(term)}\b", replacement, spoken)

    return re.sub(r"\s+", " ", spoken).strip()


class LocalPiperTTS:
    """Thread-safe Piper TTS synthesizer using official id_ID-news_tts-medium ONNX voice."""

    HF_BASE = "https://huggingface.co/rhasspy/piper-voices/resolve/main"
    media_type = "audio/wav"

    def __init__(self, model_name: str = "id_ID-news_tts-medium", cache_dir: str | Path = ".cache/piper") -> None:
        self.model_name = model_name
        self.cache_dir = Path(cache_dir)
        self._voice = None
        self._lock = threading.Lock()

    def _model_paths(self) -> tuple[Path, Path]:
        onnx_path = self.cache_dir / f"{self.model_name}.onnx"
        json_path = self.cache_dir / f"{self.model_name}.onnx.json"
        return onnx_path, json_path

    def _hf_urls(self) -> tuple[str, str]:
        # Pattern: id/id_ID/news_tts/medium/id_ID-news_tts-medium.onnx
        locale, rest = self.model_name.split("-", 1)
        lang = locale.split("_")[0]
        voice_name, quality = rest.rsplit("-", 1)
        rel = f"{lang}/{locale}/{voice_name}/{quality}/{self.model_name}"
        return f"{self.HF_BASE}/{rel}.onnx", f"{self.HF_BASE}/{rel}.onnx.json"

    def ensure_model_files(self) -> Path:
        onnx_path, json_path = self._model_paths()
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        onnx_url, json_url = self._hf_urls()
        for target, url in ((onnx_path, onnx_url), (json_path, json_url)):
            if not target.exists() or target.stat().st_size == 0:
                fd, tmp_name = tempfile.mkstemp(dir=self.cache_dir, suffix=".part")
                Path(tmp_name).unlink(missing_ok=True)
                try:
                    urllib.request.urlretrieve(url, tmp_name)
                    Path(tmp_name).replace(target)
                finally:
                    import os

                    try:
                        os.close(fd)
                    except OSError:
                        pass
                    Path(tmp_name).unlink(missing_ok=True)
        return onnx_path

    @property
    def is_loaded(self) -> bool:
        return self._voice is not None

    def is_available_on_disk(self) -> bool:
        onnx_path, json_path = self._model_paths()
        return onnx_path.exists() and json_path.exists()

    def _get_voice(self):
        with self._lock:
            if self._voice is None:
                from piper_tts import PiperVoice  # type: ignore[import-not-found]

                onnx_path = self.ensure_model_files()
                self._voice = PiperVoice.load(str(onnx_path))
            return self._voice

    def preload(self) -> None:
        self._get_voice()

    def _synthesize_sync(self, text: str) -> tuple[bytes, float]:
        from piper_tts import SynthesisConfig  # type: ignore[import-not-found]

        voice = self._get_voice()
        spoken_text = normalize_text_for_speech(text)
        if not spoken_text:
            raise TTSSynthesisError("Teks untuk sintesis suara kosong.")

        t0 = time.perf_counter()
        buf = io.BytesIO()
        syn_config = SynthesisConfig(sentence_silence=0.25, length_scale=1.02)
        with wave.open(buf, "wb") as wav_file:
            voice.synthesize_wav(spoken_text, wav_file, syn_config=syn_config)
        wav_bytes = buf.getvalue()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if len(wav_bytes) <= 44:
            raise TTSSynthesisError("Audio WAV hasil sintesis kosong.")
        return wav_bytes, elapsed_ms

    async def synthesize(self, text: str, timeout_seconds: float = 25.0) -> tuple[bytes, float]:
        """Synthesize normalized Indonesian speech into WAV bytes asynchronously."""
        try:
            return await asyncio.wait_for(
                asyncio.to_thread(self._synthesize_sync, text),
                timeout=timeout_seconds,
            )
        except TTSSynthesisError:
            raise
        except asyncio.TimeoutError as exc:
            raise TTSSynthesisError("Sintesis audio TTS melebihi batas waktu.") from exc
        except Exception as exc:
            raise TTSSynthesisError(f"Penyedia TTS gagal menghasilkan audio: {exc}") from exc
