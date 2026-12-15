export type SessionMode = "defense_hall" | "interview_1v1";
export type AudienceState = "nodding" | "taking_notes" | "checking_phone" | "drowsy" | "applause" | "questioning";
export type GazeZone = "AUDIENCE_CENTER" | "AUDIENCE_SIDES" | "LOOKING_DOWN_NOTES" | "LOOKING_AT_SLIDE_OR_AWAY";
export type AlignmentStatus = "GOOD_ELABORATION" | "PARROT_READING" | "OFF_SLIDE_DRIFT" | "NO_SLIDE";
export type QuadrantType = "MASTER" | "EMPTY_PITCH" | "HIDDEN_GEM" | "NEEDS_WORK";

export interface DeliveryMetrics {
  f0_mean_hz: number;
  f0_std_hz: number;
  pitch_expressiveness: number;
  rms_db: number;
  jitter_pct: number;
  shimmer_pct: number;
  pause_ratio: number;
  wpm: number;
  filler_count: number;
  recent_fillers: string[];
  gaze_zone: GazeZone;
  head_yaw_deg: number;
  head_pitch_deg: number;
  head_roll_deg: number;
  gesture_state: string;
  gesture_energy: number;
}

export interface AlignmentMetrics {
  slide_idx: number;
  status: AlignmentStatus;
  semantic_similarity: number;
  rouge_l_overlap: number;
  slide_word_count: number;
  slide_too_dense: boolean;
  best_matching_slide?: number;
  slide_mismatch?: boolean;
}

export interface LiveTelemetry {
  type: "telemetry";
  timestamp_sec: number;
  engagement: number;
  audience_state: AudienceState;
  transcript_chunk: string;
  full_transcript: string;
  delivery: DeliveryMetrics;
  alignment: AlignmentMetrics;
  live_alerts: string[];
}

export interface XAIEvent {
  timestamp_sec: number;
  category: string;
  severity: "low" | "medium" | "high";
  title: string;
  transcript_excerpt: string;
  observation: string;
  impact: string;
  suggestion: string;
}

export interface GraphNode {
  id: string;
  label: string;
  node_type: "CLAIM" | "EVIDENCE" | "FLUFF" | "GAP" | "CONTRADICTION";
  full_text?: string;
  report_ref?: string | null;
  timestamp_sec?: number;
}

export interface GraphEdge {
  source: string;
  target: string;
  relation: string;
}

export interface DefenseQuestion {
  question_id: string;
  judge_index: number;
  judge_role: string;
  question_text: string;
  target_issue: string;
  audio_b64?: string | null;
  use_browser_tts_fallback: boolean;
}

export interface SessionReport {
  session_id: string;
  mode: SessionMode;
  delivery_score: number;
  content_score: number;
  overall_score: number;
  quadrant: QuadrantType;
  quadrant_label: string;
  quadrant_summary: string;
  evidence_to_claim_ratio: number;
  claim_count: number;
  evidence_count: number;
  fluff_count: number;
  contradiction_count: number;
  total_wpm: number;
  total_fillers: number;
  audience_eye_contact_pct: number;
  xai_timeline: XAIEvent[];
  claim_evidence_graph: { nodes: GraphNode[]; edges: GraphEdge[] };
  defense_questions: DefenseQuestion[];
  channel_contributions: Record<string, number>;
  full_transcript: string;
  report_coverage_ratio?: number;
  missing_report_points?: string[];
  content_rubric?: Record<string, number>;
}

export interface CreateSessionResponse {
  session_id: string;
  mode: SessionMode;
  language: string;
  slide_count: number;
  slide_urls: string[];
  has_report: boolean;
  slide_warnings: string[];
}

export interface RealTalkSample {
  id: string;
  title: string;
  subtitle: string;
  language: string;
  slide_count: number;
  video_url: string;
}

export interface DefenseAnswerResponse {
  question_id: string;
  score: number;
  judge_role: string;
  feedback_text: string;
  has_concrete_evidence: boolean;
  audio_b64?: string | null;
  use_browser_tts_fallback: boolean;
}

export interface Live2DCharacterInfo {
  key: string;
  name: string;
  stage_name: string;
  role: string;
  color: string;
  model_url: string;
  available_motions: string[];
  has_mask_motions: boolean;
}

export type VoiceProvider = "rvc_local" | "edge_persona" | "fish_audio" | "gpt_sovits";

export interface CharacterVoiceProfile {
  fish_reference_id: string;
  gpt_sovits_ref_audio: string;
  gpt_sovits_prompt_text: string;
  rvc_f0_up_key: number;
  rvc_index_rate: number;
}

export interface RvcModelStatus {
  folder: string;
  available: boolean;
  pth_file: string | null;
  index_file: string | null;
  sr: number;
}

export interface UserInfo {
  id: number;
  username: string;
  display_name: string;
}

export interface SessionHistoryItem {
  id: string;
  mode: SessionMode;
  slide_count: number;
  overall_score: number;
  delivery_score: number;
  content_score: number;
  quadrant: string;
  created_at: string;
}

export interface VoiceConfig {
  provider: VoiceProvider;
  fish_api_key: string;
  gpt_sovits_url: string;
  characters: Record<string, CharacterVoiceProfile>;
}
