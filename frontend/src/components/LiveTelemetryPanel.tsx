import React from "react";
import { AlertTriangle, Eye, Gauge, Mic, Presentation } from "lucide-react";
import type { LiveTelemetry } from "../types";

interface Props {
  telemetry: LiveTelemetry | null;
  isRecording: boolean;
  onJumpToSlide?: (slideIdx: number) => void;
}

const ALERT_LABELS: Record<string, string> = {
  PARROT_READING: "Đọc vẹt nguyên chữ trên Slide!",
  OFF_SLIDE_DRIFT: "Nói lạc đề / Quên chuyển Slide",
  MONOTONE_VOICE: "Giọng nói đều đều (thiếu nhấn nhá F0)",
  VOICE_TREMOR: "Giọng hơi run (Jitter/Shimmer cao)",
  SPEAKING_TOO_FAST: "Nói quá nhanh (>175 WPM)",
  SPEAKING_TOO_SLOW: "Nói hơi chậm (<80 WPM)",
  FILLER_SPIKE: "Nhiều từ đệm ('ờ, à, thì là')",
  GAZE_AVOIDANCE: "Thiếu giao tiếp ánh mắt với Hội đồng",
};

const STATE_LABELS: Record<string, { label: string; color: string }> = {
  nodding: { label: "Chăm chú gật đầu", color: "#4ade80" },
  taking_notes: { label: "Đang ghi chép", color: "#38bdf8" },
  checking_phone: { label: "Mất tập trung", color: "#facc15" },
  drowsy: { label: "Ngáp / Buồn ngủ", color: "#f87171" },
  applause: { label: "Vỗ tay", color: "#4ade80" },
  questioning: { label: "Đang đặt câu hỏi", color: "#c084fc" },
};

export const LiveTelemetryPanel: React.FC<Props> = ({ telemetry, isRecording, onJumpToSlide }) => {
  const eng = telemetry ? Math.round(telemetry.engagement * 100) : 72;
  const wpm = telemetry?.delivery.wpm ?? 0;
  const pitchExpr = telemetry ? Math.round(telemetry.delivery.pitch_expressiveness * 100) : 50;
  const gaze = telemetry?.delivery.gaze_zone ?? "AUDIENCE_CENTER";
  const align = telemetry?.alignment.status ?? "NO_SLIDE";
  const audState = telemetry?.audience_state ?? "nodding";
  const stateMeta = STATE_LABELS[audState] || { label: audState, color: "#94a3b8" };

  return (
    <div
      className="air-wire-card sc-animate-in"
      style={{
        padding: 14,
        display: "flex",
        flexDirection: "column",
        gap: 10,
        color: "var(--text-primary)",
      }}
    >
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
        <span style={{ fontSize: 12, fontWeight: 700, color: "var(--accent-gold)", letterSpacing: "0.08em", textTransform: "uppercase" }}>
          AI Telemetry Trực Tiếp
        </span>
        <span
          className="sc-mono"
          style={{
            fontSize: 10.5,
            padding: "3px 9px",
            borderRadius: 999,
            background: isRecording ? "rgba(190, 18, 60, 0.25)" : "rgba(212, 175, 119, 0.1)",
            border: `1px solid ${isRecording ? "rgba(251, 113, 133, 0.45)" : "var(--border-subtle)"}`,
            color: isRecording ? "#fda4af" : "var(--text-muted)",
            fontWeight: 600,
          }}
        >
          {isRecording ? "● LIVE ANALYZING" : "STANDBY"}
        </span>
      </div>

      {/* Engagement & Audience State */}
      <div style={{ background: "var(--bg-elevated)", border: "1px solid var(--border-subtle)", borderRadius: 10, padding: 12 }}>
        <div style={{ display: "flex", justifyContent: "space-between", fontSize: 13, marginBottom: 7 }}>
          <span style={{ color: "var(--text-muted)" }}>Độ thu hút Hội đồng (Multimodal)</span>
          <strong className="sc-mono" style={{ color: eng >= 70 ? "#4ade80" : eng >= 50 ? "var(--accent-gold)" : "#fb7185" }}>{eng}%</strong>
        </div>
        <div style={{ height: 7, background: "#09070e", borderRadius: 999, overflow: "hidden" }}>
          <div style={{
            width: `${eng}%`, height: "100%",
            background: eng >= 70 ? "linear-gradient(90deg, #10b981, #4ade80)" : eng >= 50 ? "linear-gradient(90deg, #8b5cf6, #e2b96f)" : "linear-gradient(90deg, #9f1239, #fb7185)",
            transition: "width 0.3s ease",
          }} />
        </div>
        <div style={{ marginTop: 8, fontSize: 12, color: "var(--text-muted)" }}>
          Phản ứng sân khấu: <strong style={{ color: stateMeta.color }}>{stateMeta.label}</strong>
        </div>
      </div>

      {telemetry?.alignment.slide_mismatch && telemetry.alignment.best_matching_slide !== undefined && (
        <div
          style={{
            background: "rgba(196, 181, 253, 0.14)",
            border: "1px solid rgba(196, 181, 253, 0.55)",
            borderRadius: 10,
            padding: "9px 11px",
            display: "flex",
            alignItems: "center",
            justifyContent: "space-between",
            gap: 8,
            fontSize: 12,
          }}
        >
          <span style={{ color: "#ddd6fe" }}>
            Lời nói khớp <strong>Slide #{telemetry.alignment.best_matching_slide + 1}</strong> hơn!
          </span>
          {onJumpToSlide && (
            <button
              onClick={() => onJumpToSlide(telemetry.alignment.best_matching_slide!)}
              style={{
                border: "none",
                borderRadius: 999,
                padding: "4px 10px",
                background: "#c4b5fd",
                color: "#120e07",
                fontWeight: 700,
                fontSize: 11,
                cursor: "pointer",
                whiteSpace: "nowrap",
              }}
            >
              Chuyển tới #{telemetry.alignment.best_matching_slide + 1}
            </button>
          )}
        </div>
      )}

      {/* 4 Core Metric Cards */}
      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 10 }}>
        <div style={{ background: "var(--bg-elevated)", border: "1px solid var(--border-subtle)", borderRadius: 10, padding: 10 }}>
          <div style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 11, color: "var(--text-muted)" }}>
            <Gauge size={13} color="var(--accent-gold)" /> Tốc độ nói
          </div>
          <div className="sc-mono" style={{ fontSize: 18, fontWeight: 700, marginTop: 4 }}>{wpm} <span style={{ fontSize: 10.5, fontWeight: 400, color: "var(--text-muted)" }}>WPM</span></div>
        </div>
        <div style={{ background: "var(--bg-elevated)", border: "1px solid var(--border-subtle)", borderRadius: 10, padding: 10 }}>
          <div style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 11, color: "var(--text-muted)" }}>
            <Mic size={13} color="var(--accent-gold)" /> Nhấn nhá F0
          </div>
          <div className="sc-mono" style={{ fontSize: 18, fontWeight: 700, marginTop: 4 }}>{pitchExpr}%</div>
        </div>
        <div style={{ background: "var(--bg-elevated)", border: "1px solid var(--border-subtle)", borderRadius: 10, padding: 10 }}>
          <div style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 11, color: "var(--text-muted)" }}>
            <Eye size={13} color="var(--accent-gold)" /> Hướng nhìn 3D
          </div>
          <div style={{ fontSize: 11.5, fontWeight: 600, marginTop: 6, color: gaze.startsWith("AUDIENCE") ? "#4ade80" : "var(--accent-gold)" }}>
            {gaze.replace(/_/g, " ")}
          </div>
        </div>
        <div style={{ background: "var(--bg-elevated)", border: "1px solid var(--border-subtle)", borderRadius: 10, padding: 10 }}>
          <div style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 11, color: "var(--text-muted)" }}>
            <Presentation size={13} color="var(--accent-gold)" /> Khớp Slide
          </div>
          <div style={{
            fontSize: 11.5, fontWeight: 600, marginTop: 6,
            color: align === "GOOD_ELABORATION" ? "#4ade80" : align === "PARROT_READING" ? "#fb7185" : "var(--accent-gold)",
          }}>
            {align}
          </div>
        </div>
      </div>

      {/* Live Alerts */}
      <div>
        <div style={{ fontSize: 12, color: "#94a3b8", marginBottom: 6 }}>Cảnh báo tức thì:</div>
        {telemetry && telemetry.live_alerts.length > 0 ? (
          <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
            {telemetry.live_alerts.map((a, i) => (
              <div key={i} style={{
                display: "flex", alignItems: "center", gap: 8, fontSize: 12,
                background: "rgba(239, 68, 68, 0.14)", border: "1px solid rgba(239, 68, 68, 0.35)",
                color: "#fca5a5", padding: "6px 10px", borderRadius: 8,
              }}>
                <AlertTriangle size={14} />
                <span>{ALERT_LABELS[a] || a}</span>
              </div>
            ))}
          </div>
        ) : (
          <div style={{ fontSize: 12, color: "#64748b", fontStyle: "italic" }}>Chưa phát hiện lỗi nghiêm trọng.</div>
        )}
      </div>

      {/* Live Transcript */}
      {telemetry?.full_transcript && (
        <div style={{ background: "#020617", borderRadius: 8, padding: 10, fontSize: 12, color: "#cbd5e1", maxHeight: 90, overflowY: "auto" }}>
          <strong style={{ color: "#38bdf8" }}>Transcript: </strong>{telemetry.full_transcript}
        </div>
      )}
    </div>
  );
};
