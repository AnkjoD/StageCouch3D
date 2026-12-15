import React from "react";
import { BookOpen, Cpu, X } from "lucide-react";

interface Props {
  open: boolean;
  onClose: () => void;
  metrics: Record<string, unknown>;
}

export const ResearchMetricsModal: React.FC<Props> = ({ open, onClose, metrics }) => {
  if (!open) return null;

  const ablation = (metrics.ablation_study as Array<{ model: string; macro_f1: number; std?: number }>) || [];
  const reg = (metrics.regression_metrics as {
    mae?: number;
    r2?: number;
    conformal_q90?: number;
    conformal_empirical_coverage_90?: number;
  }) || {};
  const citations = (metrics.citations as string[]) || [];

  return (
    <div style={{
      position: "fixed", inset: 0, zIndex: 50, background: "rgba(7, 6, 5, 0.82)",
      backdropFilter: "blur(8px)",
      display: "flex", alignItems: "center", justifyContent: "center", padding: 20,
    }}>
      <div className="sc-3d-card" style={{
        maxWidth: 760, width: "100%", maxHeight: "88vh", overflowY: "auto", padding: 24, color: "#faf6ee",
      }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 16 }}>
          <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
            <Cpu size={22} color="#c4b5fd" />
            <h2 style={{ margin: 0, fontSize: 18, color: "#ddd6fe" }}>Cơ sở Khoa học & Kết quả Thực nghiệm (Ablation Study)</h2>
          </div>
          <button onClick={onClose} style={{ background: "transparent", border: "none", color: "rgba(248, 245, 255, 0.68)", cursor: "pointer" }}>
            <X size={20} />
          </button>
        </div>

        <p style={{ color: "#cbd5e1", fontSize: 13, lineHeight: 1.5, marginTop: 0 }}>
          <strong>StageCoach 3D</strong> không phải "wrapper gọi LLM". Hệ thống kết hợp 4 luồng thuật toán chạy cục bộ:
          (1) <em>Audio DSP</em> (Pitch F0, Jitter, Shimmer), (2) <em>Vision 3D</em> (solvePnP 6DoF Head Pose & Gaze),
          (3) <em>Cross-Modal Slide Alignment</em> (ROUGE-L + Multilingual Embeddings), và (4) <em>Argumentation Mining + NLI</em>.
        </p>

        <h3 style={{ fontSize: 14, color: "#38bdf8", marginBottom: 8 }}>
          So sánh Hiệu năng Hợp nhất Đa phương thức ({String(metrics.dataset || "2,400 mẫu")})
        </h3>
        <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 13, marginBottom: 14 }}>
          <thead>
            <tr style={{ borderBottom: "1px solid #334155", textAlign: "left", color: "#94a3b8" }}>
              <th style={{ padding: "8px 6px" }}>Mô hình</th>
              <th style={{ padding: "8px 6px" }}>Macro-F1</th>
            </tr>
          </thead>
          <tbody>
            {ablation.map((row, idx) => {
              const isOurs = row.model.includes("Ours");
              return (
                <tr key={idx} style={{
                  borderBottom: "1px solid #1e293b",
                  background: isOurs ? "rgba(56, 189, 248, 0.12)" : "transparent",
                  fontWeight: isOurs ? 700 : 400,
                }}>
                  <td style={{ padding: "8px 6px", color: isOurs ? "#38bdf8" : "#e2e8f0" }}>{row.model}</td>
                  <td style={{ padding: "8px 6px", color: isOurs ? "#4ade80" : "#cbd5e1" }}>
                    {(row.macro_f1 * 100).toFixed(2)}%
                    {row.std !== undefined ? ` ± ${(row.std * 100).toFixed(2)}%` : ""}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>

        {reg.mae !== undefined && (
          <div style={{ fontSize: 12, color: "rgba(248, 245, 255, 0.78)", marginBottom: 16 }}>
            Regression Engagement Score: <strong style={{ color: "#c4b5fd" }}>MAE = {reg.mae}</strong> |{" "}
            <strong style={{ color: "#4ade80" }}>R² = {reg.r2}</strong>
            {reg.conformal_q90 !== undefined && (
              <>
                {" "} | <strong style={{ color: "#ddd6fe" }}>Conformal q90 = ±{reg.conformal_q90}</strong>
                {reg.conformal_empirical_coverage_90 !== undefined && ` (Coverage ${(reg.conformal_empirical_coverage_90 * 100).toFixed(1)}%)`}
              </>
            )}
          </div>
        )}

        <div style={{ display: "flex", alignItems: "center", gap: 8, marginBottom: 8 }}>
          <BookOpen size={16} color="#a78bfa" />
          <h3 style={{ margin: 0, fontSize: 14, color: "#a78bfa" }}>Tài liệu Khoa học Tham khảo</h3>
        </div>
        <ul style={{ margin: 0, paddingLeft: 18, fontSize: 12.5, color: "#cbd5e1", lineHeight: 1.6 }}>
          {citations.map((c, i) => <li key={i}>{c}</li>)}
        </ul>
      </div>
    </div>
  );
};
