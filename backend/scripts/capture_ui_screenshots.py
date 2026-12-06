"""Exercise the live browser pipeline and capture screenshots of its real states."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import tempfile

from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "docs" / "assets"
BASE_URL = os.getenv("ASK_NASTA_URL", "http://localhost:3000")
QUESTION = "Bagaimana model Kapanin memilih diskon?"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp, sync_playwright() as playwright:
        aiff = Path(tmp) / "mic.aiff"
        wav = aiff.with_suffix(".wav")
        subprocess.run(["say", "-v", "Damayanti", "-o", str(aiff), QUESTION], check=True)
        subprocess.run(
            ["ffmpeg", "-v", "error", "-i", str(aiff), "-ar", "48000", "-ac", "1", str(wav)],
            check=True,
        )
        browser = playwright.chromium.launch(
            executable_path=os.getenv("PLAYWRIGHT_CHROMIUM_EXECUTABLE"),
            args=[
                "--use-fake-ui-for-media-stream",
                "--use-fake-device-for-media-stream",
                f"--use-file-for-fake-audio-capture={wav}%noloop",
            ],
        )
        page = browser.new_page(viewport={"width": 1280, "height": 960}, permissions=["microphone"])
        page.goto(BASE_URL)
        expect(page.get_by_text("21 sumber", exact=False)).to_be_visible(timeout=15000)
        page.get_by_role("button", name="Rekam", exact=True).click()
        expect(page.get_by_test_id("pipeline-status")).to_contain_text("Merekam", timeout=20000)
        page.wait_for_timeout(5500)  # Give the virtual microphone time to play the fixture.
        page.get_by_role("button", name="Berhenti", exact=True).click()

        transcript = page.get_by_label("Transkrip Pertanyaan", exact=False)
        expect(page.get_by_test_id("pipeline-status")).to_contain_text("Periksa transkrip", timeout=55000)
        expect(transcript).to_be_focused()
        print("Browser microphone transcript:", transcript.input_value(), flush=True)
        transcript.fill(QUESTION)
        page.get_by_role("button", name="Kirim", exact=True).click()
        citation = page.get_by_role("button", name="Kapanin [kapanin]", exact=True)
        expect(citation).to_be_visible(timeout=135000)
        expect(page.get_by_test_id("pipeline-status")).to_contain_text("siap dibaca dan diputar", timeout=35000)
        page.get_by_role("button", name="Putar", exact=True).click()
        expect(page.get_by_role("button", name="Jeda", exact=True)).to_be_enabled()
        assert page.locator("audio").evaluate("(audio) => !audio.paused")
        page.get_by_role("button", name="Jeda", exact=True).click()
        assert page.locator("audio").evaluate("(audio) => audio.paused")
        slider = page.get_by_role("slider", name="Posisi pemutaran")
        expect(slider).to_be_visible()
        slider.press("End")
        assert page.locator("audio").evaluate("(audio) => audio.currentTime > 0")
        page.get_by_role("button", name="Putar Ulang", exact=True).click()
        expect(page.get_by_role("button", name="Jeda", exact=True)).to_be_enabled()
        page.get_by_role("button", name="Jeda", exact=True).click()
        citation.press("Enter")
        expect(page.locator("#source-kapanin")).to_be_focused()
        page.screenshot(path=OUT_DIR / "screenshot-main-qa.png", full_page=True, animations="disabled")

        page.get_by_role("button", name="Bagaimana model Kapanin memilih diskon?", exact=True).click()
        transcript.fill("Berapa harga saham Apple hari ini?")
        page.get_by_role("button", name="Kirim", exact=True).click()
        expect(page.get_by_text("Bukti belum cukup", exact=True)).to_be_visible(timeout=20000)
        expect(page.get_by_test_id("pipeline-status")).to_contain_text("siap dibaca", timeout=35000)
        page.screenshot(path=OUT_DIR / "screenshot-abstention.png", full_page=True, animations="disabled")

        denied = browser.new_page(viewport={"width": 390, "height": 844}, is_mobile=True, has_touch=True)
        denied.add_init_script(
            """navigator.mediaDevices.getUserMedia = () =>
                Promise.reject(new DOMException('Permission denied', 'NotAllowedError'));"""
        )
        denied.goto(BASE_URL)
        expect(denied.get_by_text("21 sumber", exact=False)).to_be_visible(timeout=15000)
        denied.get_by_role("button", name="Rekam", exact=True).click()
        expect(denied.get_by_role("alert")).to_contain_text("Izin mikrofon ditolak")
        assert denied.evaluate("document.documentElement.scrollWidth === window.innerWidth")
        denied.screenshot(path=OUT_DIR / "screenshot-mic-denied.png", full_page=True, animations="disabled")

        denied.route("**/api/tts", lambda route: route.fulfill(
            status=503, json={"detail": {"message": "Audio demo tidak tersedia."}}
        ))
        denied.get_by_label("Transkrip Pertanyaan", exact=False).fill(QUESTION)
        denied.get_by_role("button", name="Kirim", exact=True).click()
        expect(denied.get_by_role("button", name="Kapanin [kapanin]", exact=True)).to_be_visible(timeout=135000)
        expect(denied.get_by_text("Audio demo tidak tersedia.", exact=False)).to_be_visible()
        expect(denied.get_by_role("button", name="Putar", exact=True)).to_be_disabled()
        denied.unroute("**/api/tts")
        denied.get_by_role("button", name="Coba audio lagi", exact=True).click()
        expect(denied.get_by_role("button", name="Putar", exact=True)).to_be_enabled(timeout=35000)
        browser.close()
    print("Captures saved to", OUT_DIR)


if __name__ == "__main__":
    main()
