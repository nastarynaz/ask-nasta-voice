# Ask Nasta Voice

Asisten portofolio berbahasa Indonesia untuk menanyakan metode, hasil, dan kontribusi Nasta. Rekam pertanyaan atau ketik langsung, periksa transkrip, lalu kirim. Setiap jawaban berdasarkan sumber menampilkan sitasi yang bisa dibuka. Pemutar membacakan jawaban, bisa melompat ke bagian tertentu, dan memakai WAV yang sama saat dijeda atau diulang.

- **Demo lengkap di Mac ini** melalui [localhost:3000](http://localhost:3000).
- **Demo publik** di [ask-nasta-voice.vercel.app](https://ask-nasta-voice.vercel.app) memakai Groq untuk transkripsi dan pemilihan kutipan. Server menghasilkan audio bahasa Indonesia yang dapat diputar melalui pemutar browser.

## Jalankan lokal

Pasang Docker dan plugin Compose. Dari root repo, jalankan:

```sh
docker compose up -d --build --wait
docker compose ps
curl -fsS http://localhost:3000/health
```

Buka [localhost:3000](http://localhost:3000). Coba pertanyaan “Bagaimana model Kapanin memilih diskon?” Tekan **Rekam**, bicara, tekan **Berhenti**, koreksi teks, lalu tekan **Kirim**. Jawaban muncul sebelum audio selesai disiapkan. Pilih sitasi untuk membuka sumber dan melihat batas interpretasinya. Jika TTS gagal, **Coba audio lagi** menjalankan ulang sintesis dengan jawaban yang sama.

Pada startup pertama, `ollama-init` mengunduh Qwen sebelum backend dimulai. Backend memuat Whisper dan Piper di latar belakang. Gunakan `/health` untuk melihat `stt_ready`, `tts_ready`, dan `llm_ready`. Docker menyimpan bobot di tiga named volume agar restart berikutnya memakai cache. Volume terukur berisi sekitar 142 MiB untuk Whisper dan 61 MiB untuk Piper. Tag Ollama melaporkan unduhan 986 MB untuk Qwen. Ukuran tersebut di luar layer image Docker. Opsi port, provider, cache, dan timeout ada di [`.env.example`](.env.example) serta [Compose](docker-compose.yml).

## Alur

```mermaid
flowchart LR
  Mic["Mikrofon browser"] --> Decode["FFmpeg dan Whisper"]
  Decode --> Editor["Editor pertanyaan / transkrip"]
  Typed["Input teks"] --> Editor
  Editor --> Retrieve["BM25 + TF-IDF"]
  Sources["Sumber portofolio terkurasi"] --> Retrieve
  Retrieve -->|Potongan relevan| Ollama["Qwen di Ollama"]
  Retrieve -->|Bukti kosong| Answer["Jawaban atau abstensi"]
  Ollama --> Validate["Validasi skema dan ID sitasi"]
  Validate --> Answer
  Answer --> UI["Teks dan tautan sumber"]
  Answer --> Piper["Normalisasi bahasa lisan dan Piper"]
  Piper --> Player["WAV dalam memori browser"]
```

| Komponen | Eksekusi default | Model dan lisensi |
| --- | --- | --- |
| Transkripsi | Backend Docker, CPU, INT8. FFmpeg menerima WebM, Ogg, WAV, MP3, dan audio MP4/M4A, lalu menghasilkan PCM mono 16 kHz. | faster-whisper 1.2.1 + Whisper base multibahasa, MIT. GPU opsional memerlukan runtime CUDA yang sesuai. [Runtime](https://github.com/SYSTRAN/faster-whisper) · [Model](https://huggingface.co/Systran/faster-whisper-base) |
| Retrieval | Backend Docker, 21 entri ringkas. BM25 menangkap nama dan istilah teknis. TF-IDF karakter membantu variasi ejaan. | Indeks dari JSON lokal, tanpa unduhan model embedding. |
| Jawaban | Ollama dalam Docker, CPU, Q4_K_M. Qwen memilih hingga dua kutipan dan backend menyusun jawaban dari teks sumbernya. Mode OpenAI-compatible opsional mengirim pertanyaan dan sumber yang relevan ke penyedia eksternal. | Qwen2.5 1.5B, Apache 2.0. [Model dan lisensi](https://ollama.com/library/qwen2.5:1.5b) |
| Sintesis | Piper 1.9.0 dalam backend Docker, CPU. WAV mono 22,05 kHz. Akronim dan angka dilafalkan dari salinan teks yang dinormalisasi. | Engine GPL-3.0-or-later. Voice `id_ID-news_tts-medium` berlabel bahasa Indonesia. Model card mencatat sumber dataset Malayalam dan hanya merujuk lisensi ke URL dataset. Lisensi bobot voice belum terverifikasi jelas. Bobot voice diunduh saat penggunaan lokal. [Engine](https://github.com/OHF-Voice/piper1-gpl) · [Model card voice](https://huggingface.co/rhasspy/piper-voices/raw/main/id/id_ID/news_tts/medium/MODEL_CARD) |
| Frontend | React 19, TypeScript, Vite, Tailwind CSS, MediaRecorder, dan pemutar HTMLAudioElement. Font Plus Jakarta Sans ikut dalam build. | Nginx menyajikan frontend sekaligus proxy API di Docker. Di Vercel, frontend bisa diarahkan ke API HTTPS dengan `VITE_API_BASE_URL` saat build. |

## Sumber dan batas jawaban

[Dataset](backend/data/portfolio_sources.json) berisi judul, URL publik, kontribusi, metode, hasil, dan batas interpretasi. Setiap entri berfungsi sebagai satu potongan sumber untuk retrieval. Contoh rujukan adalah [halaman Kapanin](https://nasta.dev/projects/kapanin), [README Kapanin](https://github.com/nastarynaz/Kapanin), [Drowsiness Detection](https://nasta.dev/projects/drowsiness-detection), dan [Alberta Wildfire](https://nasta.dev/projects/alberta-wildfire). Hasil simulasi Kapanin berlaku pada simulasi. Ringkasan publik Alberta yang digunakan mencantumkan 25.321 insiden dan 15 fitur, serta menjelaskan tujuan analisis PCA.

Backend memberi ambang relevansi absolut dan menyingkirkan hasil yang skornya jauh di bawah hasil teratas. Pertanyaan dan sumber dikirim sebagai JSON terpisah dari pesan sistem. Untuk pertanyaan spesifik tentang peran Nasta, Qwen memilih dari bagian kontribusi pribadi. Pertanyaan gabungan tetap mendapat pilihan metode dan hasil. Backend memvalidasi skema serta ID sitasi. Jika bukti kurang, aplikasi menjawab bahwa informasi belum tersedia. Ejaan proyek dan akronim bisa perlu dikoreksi setelah STT.

`POST /api/ask` mengembalikan JSON secara default. Browser meminta `application/x-ndjson` untuk menampilkan tahap penyusunan jawaban saat backend memulai inferensi, lalu menerima hasil tervalidasi. `POST /api/stt` menerima multipart dan `POST /api/tts` mengembalikan WAV di Docker atau MP3 di Vercel. `GET /api/sources` menampilkan daftar sumber.

Nginx membatasi ukuran request. Backend memeriksa jenis, batas 10 MiB, durasi 45 detik, hasil dekode, dan keheningan. Audio sementara dihapus setelah pemrosesan. Pertanyaan, transkrip, dan rekaman aplikasi tidak disimpan ke database maupun dicatat sebagai isi log. Jawaban dan audio berada di memori tab. Timeout membatasi waktu tunggu STT dan TTS, sementara pekerjaan native yang sudah berjalan dapat selesai di thread latar belakang. Kredensial provider opsional hanya dibaca di backend.

## Pengujian

```sh
docker compose exec -T backend python -m pytest -q
npm --prefix frontend ci
npm --prefix frontend test
npm --prefix frontend run build
```

Untuk mengulang pengukuran di macOS, instal `httpx`, `playwright`, Chromium Playwright, dan FFmpeg pada lingkungan pengujian. Pastikan `say -v '?'` memuat suara Damayanti. Jalankan:

```sh
python -m playwright install chromium
python backend/scripts/benchmark_pipeline.py
python backend/scripts/capture_ui_screenshots.py
```

Skrip benchmark membuat pertanyaan sintetis Indonesia dengan suara macOS Damayanti, mengirim audio WebM Opus ke Whisper, mengirim transkrip yang sudah dikoreksi ke alur jawaban, lalu menyintesis jawabannya. WER dihitung terhadap naskah yang dibacakan. Skrip browser memasukkan WAV ke mikrofon virtual Chromium. Browser memakai `MediaRecorder`, jaringan lokal, dan pemutar WAV. Pengukuran melalui mikrofon fisik dan penilaian oleh pendengar masih terbuka.

### Pengukuran 6 Desember 2026

Apple M2, RAM 8 GB, macOS 26.2. Docker Desktop aarch64 menyediakan 8 vCPU dan 3,83 GiB RAM. Model berjalan pada CPU dengan konfigurasi di atas. Berikut waktu server dalam milidetik dari satu percobaan per pertanyaan. Kolom LLM mengukur proses pemilihan kutipan Qwen. [Hasil mentah, transkrip, dan jawaban](backend/benchmark_results.json)

| Pertanyaan | STT | Retrieval | LLM | TTS | WER |
| --- | ---: | ---: | ---: | ---: | ---: |
| Diskon Kapanin | 2332,12 | 11,81 | 936,09 | 2348,03 | 0% |
| Keras dan OpenCV | 1246,19 | 8,05 | 3388,30 | 2193,54 | 0% |
| Komponen PCA Alberta | 3015,32 | 27,99 | 3235,97 | 1327,56 | 55,56% |
| Verifikasi kurir TIBA Protocol | 1647,84 | 4,38 | 740,97 | 1000,37 | 88,89% |
| Peran Nasta dalam IT Audit | 713,26 | 6,96 | 2625,95 | 1296,48 | 33,33% |
| **Median (n = 5 per tahap)** | **1647,84** | **8,05** | **2625,95** | **1327,56** | **33,33%** |

Kelima jawaban mengutip proyek yang diharapkan dan menghasilkan WAV. Kasus PCA melaporkan bahwa jumlah komponen akhir belum tersedia. Jawaban IT Audit kini menyebut peran Project Manager dan tanggung jawabnya dari sumber. Pertanyaan harga saham memicu abstensi tanpa inferensi LLM. Percobaan hotwords dan beam size yang lebih besar belum memberi perbaikan konsisten pada lima sampel yang sama. Konfigurasi Whisper base dengan beam size 3 tetap dipakai. WER menunjukkan bahwa nama proyek serta istilah teknis perlu diperiksa di editor.

Build Docker berhasil dan pemeriksaan otomatis lulus (9 backend, 2 frontend). Cakupannya meliputi pencarian sumber, jawaban teks, audio kosong, hening, rusak, durasi berlebih, timeout STT yang disimulasikan, sitasi palsu, izin mikrofon ditolak, abstensi, dan kegagalan TTS. Pengujian Chromium mencakup rekam, edit transkrip, kirim, putar, jeda, geser posisi audio, putar ulang, dan membuka sumber melalui keyboard. Setelah izin mikrofon ditolak, browser berhasil mengirim pertanyaan teks. Teks tetap tampil saat TTS disimulasikan gagal, dan tombol coba lagi berhasil mengambil audio. Pada lebar 320, 390, 768, dan 1280 piksel, UI tidak meluber dan tombol Rekam serta Kirim tingginya minimal 44 piksel.

![Ask Nasta Voice setelah merekam, mengoreksi transkrip, dan mendapat jawaban Kapanin](docs/assets/screenshot-main-qa.png)

[Tangkapan layar abstensi](docs/assets/screenshot-abstention.png) · [Tangkapan layar penolakan izin pada viewport 390 px](docs/assets/screenshot-mic-denied.png)

## Deployment API di Vercel

Jalankan Vercel CLI dari **root repo** untuk membangun React dan FastAPI dalam satu proyek. Entry point [`main.py`](main.py) memilih Groq untuk STT dan LLM. Untuk TTS, server menggunakan Azure Speech jika dikonfigurasi, atau eSpeak NG dengan suara `id`. Varian Docker menjalankan model lokal. [Bahasa eSpeak NG](https://github.com/espeak-ng/espeak-ng/blob/master/docs/languages.md)

1. Tambahkan `GROQ_API_KEY` ke environment Preview dan Production sebagai **Secret**. Default-nya memakai `whisper-large-v3-turbo` dan `openai/gpt-oss-20b`.
2. Audio server siap dengan eSpeak NG, mesin sintesis berbasis aturan berlisensi GPL. Suaranya terdengar lebih mekanis. Untuk menggunakan suara neural, tambahkan `AZURE_SPEECH_KEY` sebagai **Secret** dan `AZURE_SPEECH_REGION` sesuai lokasi resource. Voice default `id-ID-GadisNeural` bisa diubah lewat `AZURE_SPEECH_VOICE`. Kedua jalur server menghasilkan MP3. [Kode dan lisensi eSpeak NG](https://github.com/espeak-ng/espeak-ng)
3. Deploy ke Preview, cek `/health`, lalu uji rekam, transkripsi, jawaban, dan audio sebelum deploy Production. Status `stt_ready`, `llm_ready`, dan `tts_ready` di mode API menunjukkan tersedianya konfigurasi kredensial. Panggilan langsung dibutuhkan untuk memverifikasi kredensial dan kuota.

```sh
vercel deploy --project ask-nasta-voice
vercel deploy --project ask-nasta-voice --prod
```

API publik menerima maksimum 4 MiB untuk file audio, dengan durasi maksimum 45 detik. Vercel WAF membatasi POST `/api/` per IP. Audio yang sudah dinormalisasi dikirim ke Groq untuk transkripsi. Pertanyaan dan potongan sumber yang relevan dikirim ke Groq untuk pemilihan kutipan. eSpeak NG menghasilkan audio di Vercel. Azure menerima teks jawaban jika Azure Speech dikonfigurasi. Jika audio server gagal, aplikasi mencoba suara Indonesia dari browser jika tersedia. [Vercel Functions limits](https://vercel.com/docs/functions/limitations) · [Groq STT](https://console.groq.com/docs/speech-to-text) · [Groq structured outputs](https://console.groq.com/docs/structured-outputs) · [Azure Speech REST](https://learn.microsoft.com/en-us/azure/ai-services/speech-service/rest-text-to-speech)

Untuk mencoba build API secara lokal, build frontend dengan `npm --prefix frontend ci && npm --prefix frontend run build`, pasang `requirements.txt` root di virtualenv Python, lalu jalankan `python -m uvicorn main:app --port 8080` dengan kredensial di environment proses. Anda juga dapat menaruh kredensial di `backend/.env` yang diabaikan Git. Instruksi Docker di atas menjalankan varian model lokal.
