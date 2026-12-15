import React, { useState } from "react";
import { AlertTriangle, CheckCircle2, Loader2, MessageSquare, Network, Send, Volume2 } from "lucide-react";
import type { DefenseAnswerResponse, DefenseQuestion, SessionReport, XAIEvent } from "../types";
import { ClaimEvidenceGraphView } from "./ClaimEvidenceGraphView";

interface Props {
  report: SessionReport;
  onPlayJudgeAudio: (q: DefenseQuestion) => Promise<void> | void;
  onSubmitAnswer: (questionId: string, answerText: string) => Promise<DefenseAnswerResponse>;
}

const RUBRIC_LABELS: Array<[string, string]> = [
  ["evidence_strength", "Sức mạnh Dẫn chứng định lượng"],
  ["report_coverage", "Độ bao phủ Báo cáo gốc"],
  ["factual_consistency", "Nhất quán Số liệu & Ngữ nghĩa"],
  ["conciseness_clarity", "Độ súc tích & Rõ ràng"],
];

const ISSUE_BADGES: Record<string, string> = {
  FACT_CONTRADICTION: "Mâu thuẫn số liệu",
  OMITTED_REPORT_POINT: "Xoáy vào ý bỏ sót",
  UNSUPPORTED_CLAIM: "Thiếu bằng chứng",
  CORE_NOVELTY: "Tính mới cốt lõi",
  SYSTEM_ROBUSTNESS: "Độ ổn định hệ thống",
  PRACTICAL_IMPACT: "Tính thực tiễn",
};

export const PostSessionReport: React.FC<Props> = ({ report, onPlayJudgeAudio, onSubmitAnswer }) => {
  const [selectedEvent, setSelectedEvent] = useState<XAIEvent | null>(report.xai_timeline[0] || null);
  const [answers, setAnswers] = useState<Record<string, string>>({});
  const [evals, setEvals] = useState<Record<string, DefenseAnswerResponse>>({});
  const [loadingQ, setLoadingQ] = useState<string | null>(null);
  const [loadingAudioQ, setLoadingAudioQ] = useState<string | null>(null);

  const handleSend = async (q: DefenseQuestion) => {
    const txt = (answers[q.question_id] || "").trim();
    if (!txt) return;
    setLoadingQ(q.question_id);
    try {
      const res = await onSubmitAnswer(q.question_id, txt);
      setEvals((prev) => ({ ...prev, [q.question_id]: res }));
    } finally {
      setLoadingQ(null);
    }
  };

  const rubric = report.content_rubric || {};
  const missingPoints = report.missing_report_points || [];

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 18, marginTop: 18 }}>
      {/* Top Summary & 2D Quadrant */}
      <div style={{ display: "grid", gridTemplateColumns: "1.2fr 1fr", gap: 16 }}>
        <div className="sc-3d-card" style={{ padding: 20 }}>
          <div style={{ fontSize: 12, color: "var(--accent-gold)", fontWeight: 700, textTransform: "uppercase", letterSpacing: "0.06em" }}>
            Kết quả Đánh giá 2 Trục (Phong thái × Độ đặc Nội dung)
          </div>
          <h3 style={{ margin: "8px 0 4px", fontSize: 20, color: "#faf6ee" }}>{report.quadrant_label}</h3>
          <p style={{ margin: "0 0 14px", fontSize: 13, color: "rgba(248, 245, 255, 0.72)" }}>{report.quadrant_summary}</p>

          <div style={{ display: "grid", gridTemplateColumns: "repeat(4, 1fr)", gap: 10 }}>
            <div style={{ background: "rgba(245, 240, 255, 0.05)", border: "1px solid rgba(196, 181, 253, 0.18)", padding: 10, borderRadius: 10 }}>
              <div style={{ fontSize: 11, color: "rgba(248, 245, 255, 0.62)" }}>Phong thái</div>
              <div className="sc-mono" style={{ fontSize: 20, fontWeight: 700, color: "#c4b5fd" }}>{report.delivery_score}</div>
            </div>
            <div style={{ background: "rgba(245, 240, 255, 0.05)", border: "1px solid rgba(196, 181, 253, 0.18)", padding: 10, borderRadius: 10 }}>
              <div style={{ fontSize: 11, color: "rgba(248, 245, 255, 0.62)" }}>Nội dung</div>
              <div className="sc-mono" style={{ fontSize: 20, fontWeight: 700, color: "#ddd6fe" }}>{report.content_score}</div>
            </div>
            <div style={{ background: "rgba(245, 240, 255, 0.05)", border: "1px solid rgba(196, 181, 253, 0.18)", padding: 10, borderRadius: 10 }}>
              <div style={{ fontSize: 11, color: "rgba(248, 245, 255, 0.62)" }}>Bằng chứng/Claim</div>
              <div className="sc-mono" style={{ fontSize: 20, fontWeight: 700, color: "#4ade80" }}>{report.evidence_to_claim_ratio}</div>
            </div>
            <div style={{ background: "rgba(245, 240, 255, 0.05)", border: "1px solid rgba(196, 181, 253, 0.18)", padding: 10, borderRadius: 10 }}>
              <div style={{ fontSize: 11, color: "rgba(248, 245, 255, 0.62)" }}>Mâu thuẫn số liệu</div>
              <div className="sc-mono" style={{ fontSize: 20, fontWeight: 700, color: report.contradiction_count > 0 ? "#fb7185" : "#4ade80" }}>
                {report.contradiction_count}
              </div>
            </div>
          </div>

          {Object.keys(rubric).length > 0 && (
            <div style={{ marginTop: 14, paddingTop: 12, borderTop: "1px solid rgba(196, 181, 253, 0.16)" }}>
              <div style={{ fontSize: 11.5, color: "#c4b5fd", fontWeight: 600, marginBottom: 8 }}>
                Rubric Chấm Nội Dung 4 Tiêu Chí (0–100)
              </div>
              <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 10 }}>
                {RUBRIC_LABELS.map(([key, label]) => {
                  const val = Math.round(rubric[key] ?? 0);
                  return (
                    <div key={key} style={{ fontSize: 11.5 }}>
                      <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 4, color: "rgba(248, 245, 255, 0.8)" }}>
                        <span>{label}</span>
                        <strong className="sc-mono" style={{ color: val >= 70 ? "#4ade80" : "#c4b5fd" }}>{val}</strong>
                      </div>
                      <div style={{ height: 6, background: "rgba(0,0,0,0.45)", borderRadius: 999, overflow: "hidden" }}>
                        <div
                          style={{
                            width: `${Math.min(100, Math.max(0, val))}%`,
                            height: "100%",
                            background: val >= 70 ? "linear-gradient(90deg, #10b981, #4ade80)" : "linear-gradient(90deg, #8b5cf6, #c4b5fd)",
                            transition: "width 0.4s ease",
                          }}
                        />
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          )}

          {report.channel_contributions && Object.keys(report.channel_contributions).length > 0 && (
            <div style={{ marginTop: 12, paddingTop: 10, borderTop: "1px solid rgba(196, 181, 253, 0.16)" }}>
              <div style={{ fontSize: 11, color: "rgba(248, 245, 255, 0.62)", marginBottom: 6 }}>
                Đóng góp từng kênh đa phương thức (Model-Derived XAI)
              </div>
              <div style={{ display: "flex", flexWrap: "wrap", gap: 6 }}>
                {(
                  [
                    ["prosody", "Ngữ điệu giọng"],
                    ["pacing", "Tốc độ nói"],
                    ["gaze", "Giao tiếp mắt 3D"],
                    ["gesture", "Cử chỉ tay"],
                    ["slide_alignment", "Khớp Slide"],
                    ["fluency", "Độ trôi chảy"],
                  ] as const
                ).map(([key, label]) => {
                  const val = report.channel_contributions?.[key] ?? 0;
                  const pos = val >= 0;
                  return (
                    <span
                      key={key}
                      style={{
                        fontSize: 11,
                        padding: "3px 9px",
                        borderRadius: 999,
                        background: "rgba(12, 10, 16, 0.6)",
                        border: `1px solid ${pos ? "rgba(74, 222, 128, 0.4)" : "rgba(251, 113, 133, 0.45)"}`,
                        color: pos ? "#4ade80" : "#fb7185",
                      }}
                    >
                      {label}: <strong>{pos ? `+${val.toFixed(1)}` : val.toFixed(1)}</strong>
                    </span>
                  );
                })}
              </div>
            </div>
          )}
        </div>

        {/* 2D Quadrant Visual */}
        <div className="sc-3d-card" style={{ padding: 20, display: "flex", flexDirection: "column", justifyContent: "center" }}>
          <div style={{ fontSize: 12, color: "var(--accent-gold)", fontWeight: 700, marginBottom: 10 }}>
            Vị trí trên Ma trận 2D (Delivery × Content)
          </div>
          <div style={{ position: "relative", height: 170, background: "rgba(8, 7, 11, 0.72)", borderRadius: 10, border: "1px solid rgba(196, 181, 253, 0.24)" }}>
            <div style={{ position: "absolute", left: "50%", top: 0, bottom: 0, width: 1, background: "rgba(196, 181, 253, 0.22)" }} />
            <div style={{ position: "absolute", top: "50%", left: 0, right: 0, height: 1, background: "rgba(196, 181, 253, 0.22)" }} />
            <span style={{ position: "absolute", top: 6, right: 8, fontSize: 10, color: "#4ade80" }}>Sẵn sàng (Master)</span>
            <span style={{ position: "absolute", bottom: 6, right: 8, fontSize: 10, color: "#facc15" }}>Chém gió (Empty Pitch)</span>
            <span style={{ position: "absolute", top: 6, left: 8, fontSize: 10, color: "#c4b5fd" }}>Giỏi nhưng Run</span>
            <span style={{ position: "absolute", bottom: 6, left: 8, fontSize: 10, color: "#fb7185" }}>Cần luyện thêm</span>
            <div
              style={{
                position: "absolute",
                left: `${Math.min(94, Math.max(6, report.delivery_score))}%`,
                bottom: `${Math.min(90, Math.max(10, report.content_score))}%`,
                width: 15,
                height: 15,
                borderRadius: "50%",
                background: "#c4b5fd",
                boxShadow: "0 0 14px rgba(196, 181, 253, 0.85)",
                border: "2px solid #faf6ee",
                transform: "translate(-50%, 50%)",
              }}
              title={`Delivery ${report.delivery_score}, Content ${report.content_score}`}
            />
          </div>
          {missingPoints.length > 0 && (
            <div style={{ marginTop: 12, padding: 10, borderRadius: 10, background: "rgba(196, 181, 253, 0.08)", border: "1px solid rgba(196, 181, 253, 0.28)", fontSize: 12 }}>
              <div style={{ display: "flex", alignItems: "center", gap: 6, color: "#ddd6fe", fontWeight: 700, marginBottom: 4 }}>
                <AlertTriangle size={14} /> Ý quan trọng trong Báo cáo bị bỏ sót:
              </div>
              <ul style={{ margin: 0, paddingLeft: 18, color: "rgba(248, 245, 255, 0.8)" }}>
                {missingPoints.slice(0, 3).map((pt, i) => (
                  <li key={i}>{pt}</li>
                ))}
              </ul>
            </div>
          )}
        </div>
      </div>

      {/* XAI Timeline */}
      <div className="sc-3d-card" style={{ padding: 20 }}>
        <h4 style={{ margin: "0 0 10px", fontSize: 14, color: "var(--accent-gold)" }}>XAI Timeline (Bấm vào sự kiện để xem giải thích)</h4>
        {report.xai_timeline.length === 0 ? (
          <div style={{ fontSize: 13, color: "#4ade80" }}>Không phát hiện lỗi nghiêm trọng nào trong bài nói!</div>
        ) : (
          <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
            {report.xai_timeline.map((ev, i) => (
              <button
                key={i}
                onClick={() => setSelectedEvent(ev)}
                style={{
                  textAlign: "left",
                  padding: "9px 12px",
                  borderRadius: 10,
                  cursor: "pointer",
                  background: selectedEvent === ev ? "rgba(196, 181, 253, 0.14)" : "rgba(8, 7, 11, 0.6)",
                  border: `1px solid ${ev.severity === "high" ? "rgba(251, 113, 133, 0.5)" : ev.severity === "medium" ? "rgba(196, 181, 253, 0.45)" : "rgba(255, 255, 255, 0.14)"}`,
                  color: "#faf6ee",
                }}
              >
                <div style={{ fontSize: 12, fontWeight: 700 }}>[{ev.timestamp_sec}s] {ev.title}</div>
                <div style={{ fontSize: 11, color: "rgba(248, 245, 255, 0.62)", marginTop: 2 }}>{ev.transcript_excerpt.slice(0, 95)}...</div>
              </button>
            ))}
          </div>
        )}

        {selectedEvent && (
          <div style={{ marginTop: 12, padding: 12, background: "rgba(245, 240, 255, 0.05)", border: "1px solid rgba(196, 181, 253, 0.2)", borderRadius: 10, fontSize: 12.5, lineHeight: 1.55 }}>
            <div><strong style={{ color: "#c4b5fd" }}>Quan sát (Observation):</strong> {selectedEvent.observation}</div>
            <div><strong style={{ color: "#fbbf24" }}>Tác động (Impact):</strong> {selectedEvent.impact}</div>
            <div><strong style={{ color: "#4ade80" }}>Gợi ý sửa (Suggestion):</strong> {selectedEvent.suggestion}</div>
          </div>
        )}
      </div>

      {/* Interactive Claim-Evidence Graph */}
      <div className="sc-3d-card" style={{ padding: 20 }}>
        <div style={{ display: "flex", alignItems: "center", gap: 8, marginBottom: 10 }}>
          <Network size={16} color="#c4b5fd" />
          <h4 style={{ margin: 0, fontSize: 14, color: "#c4b5fd" }}>Đồ thị Luận điểm – Bằng chứng (Claim–Evidence Graph)</h4>
        </div>
        <ClaimEvidenceGraphView graph={report.claim_evidence_graph} />
      </div>

      {/* 3D Jury Defense Q&A Arena */}
      <div className="sc-3d-card" style={{ padding: 20 }}>
        <div style={{ display: "flex", alignItems: "center", gap: 8, marginBottom: 12 }}>
          <MessageSquare size={18} color="#ddd6fe" />
          <h4 style={{ margin: 0, fontSize: 15, color: "#ddd6fe" }}>Vòng Hỏi Xoáy Phản Biện 3D (Hội đồng Đọc Báo cáo)</h4>
        </div>
        <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(260px, 1fr))", gap: 14 }}>
          {report.defense_questions.map((q) => {
            const ev = evals[q.question_id];
            const issueBadge = ISSUE_BADGES[q.target_issue] || q.target_issue;
            return (
              <div
                key={q.question_id}
                style={{
                  background: "rgba(8, 7, 11, 0.65)",
                  border: "1px solid rgba(196, 181, 253, 0.22)",
                  borderRadius: 12,
                  padding: 14,
                  display: "flex",
                  flexDirection: "column",
                  gap: 10,
                  minWidth: 0,
                  overflow: "hidden",
                }}
              >
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 6 }}>
                  <div>
                    <div style={{ fontSize: 12, fontWeight: 700, color: "#c4b5fd" }}>{q.judge_role}</div>
                    <span style={{ fontSize: 10, color: "rgba(248, 245, 255, 0.58)" }}>{issueBadge}</span>
                  </div>
                  <button
                    disabled={loadingAudioQ === q.question_id}
                    onClick={async () => {
                      setLoadingAudioQ(q.question_id);
                      try {
                        await onPlayJudgeAudio(q);
                      } finally {
                        setLoadingAudioQ(null);
                      }
                    }}
                    style={{
                      display: "flex",
                      alignItems: "center",
                      gap: 4,
                      fontSize: 11,
                      background: "rgba(196, 181, 253, 0.12)",
                      border: "1px solid rgba(196, 181, 253, 0.35)",
                      color: loadingAudioQ === q.question_id ? "#c4b5fd" : "#faf6ee",
                      padding: "4px 10px",
                      borderRadius: 999,
                      cursor: loadingAudioQ === q.question_id ? "wait" : "pointer",
                    }}
                  >
                    {loadingAudioQ === q.question_id ? (
                      <><Loader2 size={13} className="sc-spin" /> Đang tạo giọng...</>
                    ) : (
                      <><Volume2 size={13} /> Nghe 3D Hỏi</>
                    )}
                  </button>
                </div>
                <div style={{ fontSize: 13, color: "#faf6ee", lineHeight: 1.45, overflowWrap: "anywhere", wordBreak: "break-word", whiteSpace: "normal" }}>{q.question_text}</div>
                <div style={{ display: "flex", gap: 6 }}>
                  <input
                    value={answers[q.question_id] || ""}
                    onChange={(e) => setAnswers((p) => ({ ...p, [q.question_id]: e.target.value }))}
                    placeholder="Nhập câu trả lời bảo vệ (kèm số liệu)..."
                    style={{
                      flex: 1,
                      background: "rgba(245, 240, 255, 0.05)",
                      border: "1px solid rgba(196, 181, 253, 0.25)",
                      borderRadius: 8,
                      padding: "7px 10px",
                      color: "#faf6ee",
                      fontSize: 12,
                    }}
                  />
                  <button
                    onClick={() => handleSend(q)}
                    disabled={loadingQ === q.question_id}
                    style={{
                      background: "linear-gradient(180deg, #ddd6fe 0%, #d8ad56 100%)",
                      border: "none",
                      borderRadius: 8,
                      padding: "0 12px",
                      color: "#120e07",
                      fontWeight: 700,
                      cursor: loadingQ === q.question_id ? "wait" : "pointer",
                    }}
                  >
                    {loadingQ === q.question_id ? <Loader2 size={14} className="sc-spin" /> : <Send size={14} />}
                  </button>
                </div>
                {ev && (
                  <div style={{ background: "rgba(245, 240, 255, 0.05)", border: "1px solid rgba(196, 181, 253, 0.2)", padding: 10, borderRadius: 8, fontSize: 12 }}>
                    <div style={{ display: "flex", alignItems: "center", gap: 6, color: ev.score >= 70 ? "#4ade80" : "#fb7185", fontWeight: 700 }}>
                      <CheckCircle2 size={14} /> Điểm phản biện: {ev.score}/100
                    </div>
                    <div style={{ color: "rgba(248, 245, 255, 0.85)", marginTop: 4 }}>{ev.feedback_text}</div>
                  </div>
                )}
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
};
