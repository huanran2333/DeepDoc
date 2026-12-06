export interface Credentials {
  email: string;
  password: string;
}

export interface PublicUser {
  id: number;
  email: string;
  created_at: string;
}

export interface TokenResponse {
  access_token: string;
  token_type: string;
}

export interface DocumentResponse {
  id: number;
  user_id: number;
  knowledge_base_id: number;
  content_version: number;
  original_filename: string;
  display_name?: string | null;
  category_id?: number | null;
  category_name?: string | null;
  tag_ids?: number[];
  tag_names?: string[];
  storage_path: string;
  content_type: string;
  file_size_bytes: number;
  sha256_digest: string;
  status: string;
  created_at: string;
  processing?: DocumentProcessing | null;
}

export interface DocumentProcessing {
  attempt_id: string;
  operation: "upload" | "retry" | "reindex";
  status: "queued" | "running" | "retry_wait" | "succeeded" | "failed";
  phase: string;
  attempt_count: number;
  max_attempts: number;
  run_after: string;
  error_code: string | null;
  published_content_version: number | null;
}

export interface DocumentTextResponse {
  id: number;
  content_version: number;
  status: string;
  extracted_text: string | null;
  extraction_error: string | null;
}

export interface DocumentBatchItem {
  position: number;
  filename: string;
  file_size_bytes: number;
  document_id: number | null;
  current_knowledge_base_id?: number | null;
  moved?: boolean;
  attempt_id: string | null;
  status: string;
  phase: string | null;
  run_after: string | null;
  error_code: string | null;
  updated_at: string;
}

export interface DocumentBatchResponse {
  batch_id: string;
  knowledge_base_id: number;
  created_at: string;
  items: DocumentBatchItem[];
}

export interface DocumentPreviewUnit {
  order: number;
  kind: string;
  start_char: number;
  end_char: number;
  locator: Record<string, unknown> | null;
  value: string;
  value_truncated: boolean;
}

export interface DocumentPreviewResponse {
  document_id: number;
  knowledge_base_id: number;
  content_version: number;
  content_type: string;
  sections: string[];
  section: string | null;
  total_units: number;
  offset: number;
  has_more: boolean;
  next_offset: number | null;
  units: DocumentPreviewUnit[];
}

export interface KnowledgeBaseResponse {
  id: number;
  name: string;
  is_default: boolean;
}

export interface ChatSessionResponse {
  id: number;
  title: string;
  created_at: string;
}

export interface ChatMessageResponse {
  id: number;
  role: "user" | "assistant";
  content: string;
  created_at: string;
}

export type RunStatus = "pending" | "running" | "completed" | "partial_completed" | "failed" | "cancelled" | "interrupted";
export type ResultKind = "answer" | "summary" | "extraction" | "comparison" | "analysis";
export interface AnalysisCoverage {
  document_id: number;
  content_version: number | null;
  total_chars: number | null;
  covered: number[][];
  uncovered: number[][];
  status: "complete" | "partial" | "unverifiable";
}
export interface AnalysisCell {
  document_id?: number;
  name?: string;
  status: "found" | "not_found" | "conflict" | "uncovered";
  value: string | null;
  citation_refs: string[];
  candidates?: { value: string; citation_refs: string[] }[];
}
export interface AnalysisResultData {
  kind: ResultKind;
  coverage: AnalysisCoverage[];
  partial: boolean;
  summary_truncated?: boolean;
  summary_output_truncated?: boolean;
  documents?: { document_id: number; items?: { text: string; citation_refs: string[] }[]; fields?: AnalysisCell[] }[];
  dimensions?: { name: string; cells: AnalysisCell[] }[];
  conclusion?: string;
  facts?: { document_id: number; text: string; citation_refs: string[] }[];
  inferences?: { text: string; fact_indexes: number[]; citation_refs?: string[] }[];
  unknowns?: string[];
}
export interface RunTaskSpec {
  kind: ResultKind;
  request: string;
  targets: number[];
  target_versions?: Record<string, number>;
  fields: string[];
  dimensions: string[];
  ambiguity?: string | null;
}
export interface RunEvent {
  run_id: string;
  seq: number;
  type: string;
  timestamp: string;
  payload: Record<string, unknown>;
}
export interface SourceMeta {
  evidence_id: string;
  status: "available" | "source_deleted" | "unverifiable";
  document_id: number | null;
  title: string | null;
  start_page: number | null;
  end_page: number | null;
}
export interface RunDetail {
  run_id: string;
  status: RunStatus;
  session_id: number;
  knowledge_base_id: number;
  selected_document_ids?: number[] | null;
    selected_skill?: string | null;
  selected_document_versions?: Record<string, number> | null;
  result_kind?: ResultKind;
  result_data?: AnalysisResultData | null;
  task_spec?: RunTaskSpec | null;
  user_message_id: number;
  assistant_message_id: number | null;
  answer: string | null;
  error_code: string | null;
  error_message: string | null;
  source_evidence_ids: string[];
  citation_refs: Record<string, string>;
  sources: SourceMeta[];
  last_event_seq: number;
  cancel_requested: boolean;
  created_at: string;
  started_at: string | null;
  finished_at: string | null;
  updated_at: string;
}
export interface RunSubmitResponse {
  run_id: string;
  status: RunStatus;
  session_id: number;
  knowledge_base_id: number;
  user_message_id: number;
  deduplicated: boolean;
}
export interface HistoricalRun {
  run_id: string;
  status: RunStatus;
  knowledge_base_id: number;
  selected_document_ids?: number[] | null;
    selected_skill?: string | null;
  selected_document_versions?: Record<string, number> | null;
  result_kind?: ResultKind;
  result_data?: AnalysisResultData | null;
  task_spec?: RunTaskSpec | null;
  user_message_id: number;
  assistant_message_id: number | null;
  answer: string | null;
  error_code: string | null;
  error_message?: string | null;
  created_at: string;
  citation_refs: Record<string, string>;
  sources: SourceMeta[];
  events: Omit<RunEvent, "run_id">[];
}
export interface SessionHistory {
  session_id: number;
  title: string;
  messages: ChatMessageResponse[];
  runs: HistoricalRun[];
  legacy_queries: unknown[];
}
export interface EvidenceDetail extends SourceMeta {
  content_version?: number;
  moved?: boolean;
  current_knowledge_base_id?: number;
  current_knowledge_base_name?: string;
  quote: string | null;
  start_char?: number | null;
  end_char?: number | null;
  locator?: Record<string, unknown> | null;
}
