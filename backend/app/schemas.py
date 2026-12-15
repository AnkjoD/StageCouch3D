"""Pydantic schemas for StageCoach 3D API and WebSocket protocol."""

from typing import Literal, Optional
from pydantic import BaseModel, Field


SessionMode = Literal["defense_hall", "interview_1v1"]
AudienceState = Literal["nodding", "taking_notes", "checking_phone", "drowsy", "applause", "questioning"]
GazeZone = Literal["AUDIENCE_CENTER", "AUDIENCE_SIDES", "LOOKING_DOWN_NOTES", "LOOKING_AT_SLIDE_OR_AWAY"]
AlignmentStatus = Literal["GOOD_ELABORATION", "PARROT_READING", "OFF_SLIDE_DRIFT", "NO_SLIDE"]
QuadrantType = Literal["MASTER", "EMPTY_PITCH", "HIDDEN_GEM", "NEEDS_WORK"]


class DeliveryMetrics(BaseModel):
    f0_mean_hz: float = 0.0
    f0_std_hz: float = 0.0
    pitch_expressiveness: float = 0.5
    rms_db: float = -40.0
    jitter_pct: float = 0.0
    shimmer_pct: float = 0.0
    pause_ratio: float = 0.0
    wpm: float = 0.0
    filler_count: int = 0
    recent_fillers: list[str] = Field(default_factory=list)
    gaze_zone: GazeZone = "AUDIENCE_CENTER"
    head_yaw_deg: float = 0.0
    head_pitch_deg: float = 0.0
    head_roll_deg: float = 0.0
    gesture_state: str = "OPEN_EXPRESSIVE"
    gesture_energy: float = 0.5


class AlignmentMetrics(BaseModel):
    slide_idx: int = 0
    status: AlignmentStatus = "NO_SLIDE"
    semantic_similarity: float = 0.0
    rouge_l_overlap: float = 0.0
    slide_word_count: int = 0
    slide_too_dense: bool = False
    best_matching_slide: int = 0
    slide_mismatch: bool = False


class LiveTelemetry(BaseModel):
    type: Literal["telemetry"] = "telemetry"
    timestamp_sec: float = 0.0
    engagement: float = 0.72
    audience_state: AudienceState = "nodding"
    transcript_chunk: str = ""
    full_transcript: str = ""
    delivery: DeliveryMetrics = Field(default_factory=DeliveryMetrics)
    alignment: AlignmentMetrics = Field(default_factory=AlignmentMetrics)
    live_alerts: list[str] = Field(default_factory=list)


class XAIEvent(BaseModel):
    timestamp_sec: float
    category: Literal["PARROT_READING", "MONOTONE_VOICE", "OFF_SLIDE_DRIFT", "GAZE_AVOIDANCE", "UNSUPPORTED_CLAIM", "FACT_CONTRADICTION", "FILLER_SPIKE", "CIRCULAR_RAMBLING"]
    severity: Literal["low", "medium", "high"]
    title: str
    transcript_excerpt: str
    observation: str
    impact: str
    suggestion: str


class GraphNode(BaseModel):
    id: str
    label: str
    node_type: Literal["CLAIM", "EVIDENCE", "FLUFF", "GAP", "CONTRADICTION"]
    full_text: str = ""
    report_ref: Optional[str] = None
    timestamp_sec: float = 0.0
    


class GraphEdge(BaseModel):
    source: str
    target: str
    relation: str


class ClaimEvidenceGraph(BaseModel):
    nodes: list[GraphNode] = Field(default_factory=list)
    edges: list[GraphEdge] = Field(default_factory=list)


class DefenseQuestion(BaseModel):
    question_id: str
    judge_index: int
    judge_role: str
    question_text: str
    target_issue: str
    audio_b64: Optional[str] = None
    use_browser_tts_fallback: bool = False


class SessionReport(BaseModel):
    session_id: str
    mode: SessionMode
    delivery_score: float
    content_score: float
    overall_score: float
    quadrant: QuadrantType
    quadrant_label: str
    quadrant_summary: str
    evidence_to_claim_ratio: float
    claim_count: int
    evidence_count: int
    fluff_count: int
    contradiction_count: int
    total_wpm: float
    total_fillers: int
    audience_eye_contact_pct: float
    xai_timeline: list[XAIEvent] = Field(default_factory=list)
    claim_evidence_graph: ClaimEvidenceGraph = Field(default_factory=ClaimEvidenceGraph)
    defense_questions: list[DefenseQuestion] = Field(default_factory=list)
    channel_contributions: dict[str, float] = Field(default_factory=dict)
    full_transcript: str = ""
    report_coverage_ratio: float = 1.0
    missing_report_points: list[str] = Field(default_factory=list)
    content_rubric: dict[str, float] = Field(default_factory=dict)


class CreateSessionResponse(BaseModel):
    session_id: str
    mode: SessionMode
    language: str
    slide_count: int
    slide_urls: list[str]
    has_report: bool
    slide_warnings: list[str] = Field(default_factory=list)


class SimulateRequest(BaseModel):
    scenario: Literal["good_defense", "parrot_and_bs"] = "parrot_and_bs"


class DefenseAnswerRequest(BaseModel):
    question_id: str
    answer_text: str


class DefenseAnswerResponse(BaseModel):
    question_id: str
    score: float
    judge_role: str
    feedback_text: str
    has_concrete_evidence: bool
    audio_b64: Optional[str] = None
    use_browser_tts_fallback: bool = False
