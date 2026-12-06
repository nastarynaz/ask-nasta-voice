export type PipelineStage =
  | 'idle'
  | 'requesting_mic'
  | 'recording'
  | 'transcribing'
  | 'transcript_ready'
  | 'retrieving'
  | 'answering'
  | 'synthesizing_audio'
  | 'ready'
  | 'error'

export interface PortfolioSourceItem {
  id: string
  title: string
  url: string
  repo_url?: string | null
  live_demo?: string | null
  tech_stack: string[]
  summary: string
  personal_contribution: string
  method: string
  results: string
  interpretation_limits: string
  score: number
}

export interface CitationItem {
  source_id: string
  evidence_note: string
}

export interface AskResponse {
  answer: string
  spoken_preview: string
  grounded: boolean
  abstention_reason?: string | null
  citations: CitationItem[]
  sources: PortfolioSourceItem[]
  provider: string
  model: string
  timings: {
    retrieval_ms: number
    llm_ms: number
  }
}

export interface STTResponse {
  transcript: string
  duration_ms: number
  stt_latency_ms: number
  model: string
  language: string
}

export interface HealthResponse {
  status: 'ok' | 'degraded'
  stt_model: string
  stt_ready: boolean
  tts_model: string
  tts_ready: boolean
  llm_provider: string
  llm_model: string
  llm_ready: boolean
  sources_count: number
}

export interface LatencyMetrics {
  sttMs: number | null
  retrievalMs: number | null
  llmMs: number | null
  ttsMs: number | null
}
