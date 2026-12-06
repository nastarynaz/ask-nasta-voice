import type { AskResponse, HealthResponse, STTResponse } from './types'

const API_BASE = (import.meta.env.VITE_API_BASE_URL as string | undefined)?.replace(/\/+$/, '') ?? ''

async function parseErrorMessage(resp: Response, fallback: string): Promise<string> {
  try {
    const data = await resp.json()
    if (typeof data?.detail === 'string') return data.detail
    if (typeof data?.detail?.message === 'string') return data.detail.message
  } catch {
    // Ignore non-JSON error bodies
  }
  return resp.status === 429 ? 'Terlalu banyak permintaan. Coba lagi sebentar.' : fallback
}

export async function fetchHealth(): Promise<HealthResponse> {
  const resp = await fetch(`${API_BASE}/health`, { signal: AbortSignal.timeout(5000), cache: 'no-store' })
  if (!resp.ok || !resp.headers.get('Content-Type')?.includes('application/json')) {
    throw new Error('Backend belum dapat dihubungi.')
  }
  return resp.json()
}

export async function transcribeAudio(blob: Blob, filename = 'recording.webm'): Promise<STTResponse> {
  const form = new FormData()
  form.append('file', blob, filename)

  const resp = await fetch(`${API_BASE}/api/stt`, {
    method: 'POST',
    body: form,
  })
  if (!resp.ok) {
    throw new Error(await parseErrorMessage(resp, 'Gagal mentranskripsikan audio.'))
  }
  return resp.json()
}

export async function askPortfolio(
  question: string,
  mode: 'voice' | 'text',
  onAnswering: () => void,
): Promise<AskResponse> {
  const resp = await fetch(`${API_BASE}/api/ask`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', Accept: 'application/x-ndjson' },
    body: JSON.stringify({ question, mode }),
  })
  if (!resp.ok) {
    throw new Error(await parseErrorMessage(resp, 'Gagal menyusun jawaban portofolio.'))
  }
  if (!resp.body || !resp.headers.get('Content-Type')?.includes('application/x-ndjson')) {
    throw new Error('Backend portofolio belum terhubung.')
  }

  const reader = resp.body.pipeThrough(new TextDecoderStream()).getReader()
  let pending = ''
  try {
    for (;;) {
      const { value, done } = await reader.read()
      if (done) break
      pending += value
      const lines = pending.split('\n')
      pending = lines.pop() ?? ''
      for (const line of lines) {
        const event = JSON.parse(line) as { stage?: string; result?: AskResponse; error?: string }
        if (event.stage === 'answering') onAnswering()
        if (event.error) throw new Error(event.error)
        if (event.result) return event.result
      }
    }
  } finally {
    await reader.cancel()
    reader.releaseLock()
  }
  throw new Error('Koneksi terputus sebelum jawaban diterima.')
}

export async function synthesizeSpeech(text: string): Promise<{ blob: Blob; ttsLatencyMs: number | null }> {
  const resp = await fetch(`${API_BASE}/api/tts`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ text }),
  })
  if (!resp.ok) {
    throw new Error(await parseErrorMessage(resp, 'Layanan TTS gagal menghasilkan audio.'))
  }
  const latencyHeader = resp.headers.get('X-TTS-Latency-Ms')
  const ttsLatencyMs = latencyHeader ? Number.parseFloat(latencyHeader) : null
  const blob = await resp.blob()
  return { blob, ttsLatencyMs: Number.isFinite(ttsLatencyMs) ? ttsLatencyMs : null }
}
