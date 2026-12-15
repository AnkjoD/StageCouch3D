import type {
  CreateSessionResponse,
  DefenseAnswerResponse,
  Live2DCharacterInfo,
  LiveTelemetry,
  SessionHistoryItem,
  SessionMode,
  SessionReport,
  UserInfo,
  VoiceConfig,
} from "../types";

const RAW_API_BASE = (import.meta.env.VITE_API_BASE as string | undefined) ?? "http://localhost:8000";
export const API_BASE = RAW_API_BASE === "/" ? "" : RAW_API_BASE.replace(/\/$/, "");
export const WS_BASE = API_BASE
  ? API_BASE.replace(/^http/, "ws")
  : `${window.location.protocol === "https:" ? "wss:" : "ws:"}//${window.location.host}`;

const TOKEN_KEY = "stagecoach_auth_token";

export function getAuthToken(): string | null {
  return localStorage.getItem(TOKEN_KEY);
}

export function setAuthToken(token: string | null): void {
  if (token) localStorage.setItem(TOKEN_KEY, token);
  else localStorage.removeItem(TOKEN_KEY);
}

function authHeaders(extra?: Record<string, string>): Record<string, string> {
  const token = getAuthToken();
  return {
    ...(extra || {}),
    ...(token ? { Authorization: `Bearer ${token}` } : {}),
  };
}

export async function createSession(opts: {
  mode: SessionMode;
  language: string;
  useSample?: boolean;
  slidesPdf?: File | null;
  reportPdf?: File | null;
}): Promise<CreateSessionResponse> {
  const form = new FormData();
  form.append("mode", opts.mode);
  form.append("language", opts.language);
  form.append("use_sample", opts.useSample ? "true" : "false");
  if (opts.slidesPdf) form.append("slides_pdf", opts.slidesPdf);
  if (opts.reportPdf) form.append("report_pdf", opts.reportPdf);

  const res = await fetch(`${API_BASE}/api/sessions`, {
    method: "POST",
    headers: authHeaders(),
    body: form,
  });
  if (!res.ok) throw new Error("Failed to create session");
  return res.json();
}

export async function simulateSession(
  sessionId: string,
  scenario: "good_defense" | "parrot_and_bs"
): Promise<SessionReport> {
  const res = await fetch(`${API_BASE}/api/sessions/${sessionId}/simulate`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ scenario }),
  });
  if (!res.ok) throw new Error("Simulation failed");
  return res.json();
}

export async function finalizeSession(sessionId: string): Promise<SessionReport> {
  const res = await fetch(`${API_BASE}/api/sessions/${sessionId}/finalize`, { method: "POST" });
  if (!res.ok) throw new Error("Finalize failed");
  return res.json();
}

export async function answerDefenseQuestion(
  sessionId: string,
  questionId: string,
  answerText: string
): Promise<DefenseAnswerResponse> {
  const res = await fetch(`${API_BASE}/api/sessions/${sessionId}/answer-defense`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question_id: questionId, answer_text: answerText }),
  });
  if (!res.ok) throw new Error("Defense evaluation failed");
  return res.json();
}

export async function fetchResearchMetrics(): Promise<Record<string, unknown>> {
  const res = await fetch(`${API_BASE}/api/research-metrics`);
  if (!res.ok) return {};
  return res.json();
}

export async function fetchLive2DCharacters(): Promise<Live2DCharacterInfo[]> {
  const res = await fetch(`${API_BASE}/api/live2d/characters`);
  if (!res.ok) return [];
  return res.json();
}

export async function fetchVoiceConfig(): Promise<VoiceConfig> {
  const res = await fetch(`${API_BASE}/api/voice-config`);
  if (!res.ok) throw new Error("Failed to fetch voice config");
  return res.json();
}

export async function fetchRvcStatus(): Promise<Record<string, import("../types").RvcModelStatus>> {
  const res = await fetch(`${API_BASE}/api/rvc/status`);
  if (!res.ok) return {};
  return res.json();
}

export async function saveVoiceConfig(cfg: VoiceConfig): Promise<VoiceConfig> {
  const res = await fetch(`${API_BASE}/api/voice-config`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(cfg),
  });
  if (!res.ok) throw new Error("Failed to save voice config");
  return res.json();
}

export async function testCharacterVoice(characterKey: string, text: string): Promise<{ audio_b64?: string; use_browser_tts_fallback: boolean; engine_used?: string }> {
  const res = await fetch(`${API_BASE}/api/live2d/test-voice`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ character_key: characterKey, text, language: "vi" }),
  });
  if (!res.ok) return { use_browser_tts_fallback: true };
  return res.json();
}

export async function updateSessionRoster(sessionId: string, judgeRoster: string[]): Promise<void> {
  await fetch(`${API_BASE}/api/sessions/${sessionId}/roster`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ judge_roster: judgeRoster }),
  });
}

export async function evaluateRealSample(): Promise<{
  session: import("../types").CreateSessionResponse;
  report: SessionReport;
}> {
  const res = await fetch(`${API_BASE}/api/sessions/evaluate-real-sample`, { method: "POST" });
  if (!res.ok) throw new Error("Failed to evaluate real FOSDEM sample");
  return res.json();
}

export async function fetchRealTalkSamples(): Promise<import("../types").RealTalkSample[]> {
  const res = await fetch(`${API_BASE}/api/real-talks`);
  if (!res.ok) return [];
  return res.json();
}

export async function initRealTalkSession(sampleId?: string): Promise<import("../types").CreateSessionResponse> {
  const path = sampleId ? `/api/sessions/init-real-talk/${sampleId}` : "/api/sessions/init-real-talk";
  const res = await fetch(`${API_BASE}${path}`, { method: "POST" });
  if (!res.ok) throw new Error("Failed to initialize real talk session");
  return res.json();
}

export async function uploadSessionVideo(sessionId: string, videoFile: File): Promise<SessionReport> {
  const fd = new FormData();
  fd.append("video_file", videoFile);
  fd.append("start_sec", "0");
  fd.append("max_duration_sec", "75");
  const res = await fetch(`${API_BASE}/api/sessions/${sessionId}/upload-video`, { method: "POST", body: fd });
  if (!res.ok) throw new Error("Failed to process uploaded video");
  return res.json();
}

export function connectSessionWS(
  sessionId: string,
  onTelemetry: (t: LiveTelemetry) => void
): WebSocket {
  const ws = new WebSocket(`${WS_BASE}/ws/session/${sessionId}`);
  ws.onmessage = (ev) => {
    try {
      const data = JSON.parse(ev.data);
      if (data.type === "telemetry") onTelemetry(data as LiveTelemetry);
    } catch {
      // ignore malformed frames
    }
  };
  return ws;
}

export function float32ToInt16Base64(float32: Float32Array): string {
  const int16 = new Int16Array(float32.length);
  for (let i = 0; i < float32.length; i++) {
    const s = Math.max(-1, Math.min(1, float32[i]));
    int16[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
  }
  const bytes = new Uint8Array(int16.buffer);
  let binary = "";
  for (let i = 0; i < bytes.byteLength; i++) {
    binary += String.fromCharCode(bytes[i]);
  }
  return btoa(binary);
}

export async function registerUser(
  username: string,
  password: string,
  displayName: string
): Promise<{ token: string; user: UserInfo }> {
  const res = await fetch(`${API_BASE}/api/auth/register`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ username, password, display_name: displayName }),
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.detail || "Đăng ký thất bại");
  setAuthToken(data.token);
  return data;
}

export async function loginUser(
  username: string,
  password: string
): Promise<{ token: string; user: UserInfo }> {
  const res = await fetch(`${API_BASE}/api/auth/login`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ username, password }),
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.detail || "Đăng nhập thất bại");
  setAuthToken(data.token);
  return data;
}

export async function fetchCurrentUser(): Promise<UserInfo | null> {
  if (!getAuthToken()) return null;
  const res = await fetch(`${API_BASE}/api/auth/me`, { headers: authHeaders() });
  if (!res.ok) return null;
  const data = await res.json();
  return data.user ?? null;
}

export async function fetchSessionHistory(): Promise<SessionHistoryItem[]> {
  const res = await fetch(`${API_BASE}/api/history`, { headers: authHeaders() });
  if (!res.ok) return [];
  const data = await res.json();
  return data.items ?? [];
}

export async function fetchSavedReport(sessionId: string): Promise<SessionReport> {
  const res = await fetch(`${API_BASE}/api/history/${sessionId}`, { headers: authHeaders() });
  if (!res.ok) throw new Error("Không tìm thấy báo cáo đã lưu");
  return res.json();
}
