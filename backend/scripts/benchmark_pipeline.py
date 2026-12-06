"""End-to-end live pipeline benchmark for Ask Nasta Voice (STT, Retrieval, LLM, TTS)."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import statistics
import subprocess
import tempfile
import time
import httpx

BASE_URL = "http://127.0.0.1:8000"

BENCHMARK_CASES = [
    {
        "id": "kapanin",
        "reference_text": "Bagaimana model Kapanin memilih diskon?",
        "expected_source": "kapanin",
    },
    {
        "id": "drowsiness",
        "reference_text": "Apa fungsi Keras dan OpenCV di Drowsiness Detection?",
        "expected_source": "drowsiness-detection",
    },
    {
        "id": "alberta_pca",
        "reference_text": "Berapa komponen PCA yang dipakai pada proyek Alberta Wildfire?",
        "expected_source": "alberta-wildfire",
    },
    {
        "id": "tiba_protocol",
        "reference_text": "Bagaimana TIBA Protocol memverifikasi kedatangan kurir di Monad testnet?",
        "expected_source": "tiba-protocol",
    },
    {
        "id": "it_audit",
        "reference_text": "Apa peran Nasta dalam IT Audit di RiseIT Consulting?",
        "expected_source": "it-audit",
    },
]


def compute_wer(ref: str, hyp: str) -> float:
    """Compute classic Levenshtein Word Error Rate on lowercased punctuation-stripped words."""
    import re

    r_words = re.findall(r"[a-z0-9]+", ref.lower())
    h_words = re.findall(r"[a-z0-9]+", hyp.lower())
    if not r_words:
        return 0.0
    dp = [[0] * (len(h_words) + 1) for _ in range(len(r_words) + 1)]
    for i in range(len(r_words) + 1):
        dp[i][0] = i
    for j in range(len(h_words) + 1):
        dp[0][j] = j
    for i in range(1, len(r_words) + 1):
        for j in range(1, len(h_words) + 1):
            cost = 0 if r_words[i - 1] == h_words[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    return dp[len(r_words)][len(h_words)] / len(r_words)


def generate_speech_webm(text: str, out_webm: Path) -> None:
    """Synthesize Indonesian spoken prompt using macOS Damayanti voice and encode to WebM Opus."""
    aiff_path = out_webm.with_suffix(".aiff")
    subprocess.run(["say", "-v", "Damayanti", "-o", str(aiff_path), text], check=True)
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-i", str(aiff_path), "-c:a", "libopus", str(out_webm)],
        check=True,
    )
    aiff_path.unlink(missing_ok=True)


def run_benchmark() -> None:
    with httpx.Client(base_url=BASE_URL, timeout=150.0) as client:
        health = client.get("/health").json()
        print("Health:", json.dumps(health, ensure_ascii=False))

        rows: list[dict] = []

        with tempfile.TemporaryDirectory() as tmp:
            tmpdir = Path(tmp)
            for case in BENCHMARK_CASES:
                row: dict = {"id": case["id"], "reference": case["reference_text"]}
                rows.append(row)
                webm_path = tmpdir / f"{case['id']}.webm"
                generate_speech_webm(case["reference_text"], webm_path)

                # 1. STT
                t0 = time.perf_counter()
                with webm_path.open("rb") as f:
                    r_stt = client.post("/api/stt", files={"file": (webm_path.name, f, "audio/webm")})
                stt_wall_ms = (time.perf_counter() - t0) * 1000.0
                if not r_stt.is_success:
                    row["stt_error"] = r_stt.json()
                    print(json.dumps(row, ensure_ascii=False), flush=True)
                    continue
                stt_data = r_stt.json()
                transcript = stt_data["transcript"]
                row.update(
                    transcript=transcript,
                    wer=round(compute_wer(case["reference_text"], transcript), 4),
                    stt_ms=stt_data["stt_latency_ms"],
                    stt_wall_ms=round(stt_wall_ms, 2),
                )

                # Submit the corrected transcript, as a user can do in the editor.
                row["submitted_question"] = case["reference_text"]
                r_ask = client.post("/api/ask", json={"question": row["submitted_question"], "mode": "voice"})
                if not r_ask.is_success:
                    row["ask_error"] = r_ask.json()
                    print(json.dumps(row, ensure_ascii=False), flush=True)
                    continue
                ask_data = r_ask.json()
                citations = [c["source_id"] for c in ask_data["citations"]]
                row.update(
                    grounded=ask_data["grounded"],
                    citations=citations,
                    expected_source=case["expected_source"],
                    retrieved_sources=[source["id"] for source in ask_data["sources"]],
                    retrieval_ms=ask_data["timings"]["retrieval_ms"],
                    answer=ask_data["answer"],
                )
                if ask_data["timings"]["llm_ms"] > 0:
                    row["llm_ms"] = ask_data["timings"]["llm_ms"]

                # 3. TTS
                t_tts0 = time.perf_counter()
                r_tts = client.post("/api/tts", json={"text": ask_data["answer"]})
                tts_wall_ms = (time.perf_counter() - t_tts0) * 1000.0
                if r_tts.is_success:
                    row.update(
                        tts_ms=float(r_tts.headers["X-TTS-Latency-Ms"]),
                        tts_wall_ms=round(tts_wall_ms, 2),
                        tts_wav_bytes=len(r_tts.content),
                    )
                else:
                    row["tts_error"] = r_tts.json()
                print(json.dumps(row, ensure_ascii=False), flush=True)

            # Negative/abstention test
            r_abs = client.post("/api/ask", json={"question": "Berapa harga saham Apple hari ini?", "mode": "text"})
            r_abs.raise_for_status()
            abstention = r_abs.json()

        stats = {}
        for field in ("stt_ms", "retrieval_ms", "llm_ms", "tts_ms", "wer"):
            values = [row[field] for row in rows if field in row]
            stats[field] = {"n": len(values), "median": round(statistics.median(values), 4) if values else None}

        summary = {
            "measured_at_utc": datetime.now(timezone.utc).isoformat(),
            "input": "macOS Damayanti (id_ID), synthetic speech encoded as WebM Opus",
            "n_samples": len(rows),
            "health": health,
            "stage_statistics": stats,
            "raw_trials": rows,
            "abstention_check": {
                "question": "Berapa harga saham Apple hari ini?",
                "grounded": abstention["grounded"],
                "abstention_reason": abstention["abstention_reason"],
                "answer": abstention["answer"],
            },
        }
        out_path = Path(__file__).resolve().parent.parent / "benchmark_results.json"
        out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    run_benchmark()
