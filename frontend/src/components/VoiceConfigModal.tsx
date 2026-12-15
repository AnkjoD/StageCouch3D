import React, { useEffect, useState } from "react";
import { CheckCircle2, Mic, Save, Volume2, X } from "lucide-react";
import { fetchRvcStatus, fetchVoiceConfig, saveVoiceConfig } from "../api/client";
import type { Live2DCharacterInfo, RvcModelStatus, VoiceConfig, VoiceProvider } from "../types";

interface Props {
  open: boolean;
  onClose: () => void;
  characters: Live2DCharacterInfo[];
  onTestVoice: (charKey: string, customText?: string) => void;
  voiceLoadingKey?: string | null;
  lastTestAudioUrl?: string | null;
  lastEngineUsed?: string;
}

const DEFAULT_VOICE_CONFIG: VoiceConfig = {
  provider: "rvc_local",
  fish_api_key: "",
  gpt_sovits_url: "http://127.0.0.1:9880",
  characters: {
    oblivionis: { fish_reference_id: "", gpt_sovits_ref_audio: "", gpt_sovits_prompt_text: "", rvc_f0_up_key: 3, rvc_index_rate: 0.75 },
    doloris: { fish_reference_id: "", gpt_sovits_ref_audio: "", gpt_sovits_prompt_text: "", rvc_f0_up_key: 2, rvc_index_rate: 0.75 },
    mortis: { fish_reference_id: "", gpt_sovits_ref_audio: "", gpt_sovits_prompt_text: "", rvc_f0_up_key: 1, rvc_index_rate: 0.75 },
    timoris: { fish_reference_id: "", gpt_sovits_ref_audio: "", gpt_sovits_prompt_text: "", rvc_f0_up_key: -1, rvc_index_rate: 0.75 },
    amoris: { fish_reference_id: "", gpt_sovits_ref_audio: "", gpt_sovits_prompt_text: "", rvc_f0_up_key: 4, rvc_index_rate: 0.75 },
  },
};

export const VoiceConfigModal: React.FC<Props> = ({
  open,
  onClose,
  characters,
  onTestVoice,
  voiceLoadingKey,
  lastTestAudioUrl,
  lastEngineUsed,
}) => {
  const [cfg, setCfg] = useState<VoiceConfig>(DEFAULT_VOICE_CONFIG);
  const [rvcStatus, setRvcStatus] = useState<Record<string, RvcModelStatus>>({});
  const [testText, setTestText] = useState("Xin chào, tôi là thành viên Ave Mujica. Hãy trình bày rõ số liệu thực nghiệm của bạn.");
  const [saving, setSaving] = useState(false);
  const [savedMsg, setSavedMsg] = useState("");

  useEffect(() => {
    if (open) {
      fetchVoiceConfig().then(setCfg).catch(() => {});
      fetchRvcStatus().then(setRvcStatus).catch(() => {});
      setSavedMsg("");
    }
  }, [open]);

  if (!open) return null;

  const handleSave = async (nextCfg = cfg) => {
    setSaving(true);
    try {
      const updated = await saveVoiceConfig(nextCfg);
      setCfg(updated);
      setSavedMsg("Đã lưu cấu hình Voice!");
    } finally {
      setSaving(false);
    }
  };

  return (
    <div style={{
      position: "fixed", inset: 0, zIndex: 50, background: "rgba(2, 6, 23, 0.82)",
      display: "flex", alignItems: "center", justifyContent: "center", padding: 20,
    }}>
      <div style={{
        background: "#0f172a", border: "1px solid #334155", borderRadius: 16,
        maxWidth: 780, width: "100%", maxHeight: "90vh", overflowY: "auto", padding: 24, color: "#f8fafc",
      }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 14 }}>
          <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
            <Mic size={20} color="#f472b6" />
            <h2 style={{ margin: 0, fontSize: 18 }}>Cấu hình Giọng nói Nhân vật (Ave Mujica Voice)</h2>
          </div>
          <button onClick={onClose} style={{ background: "transparent", border: "none", color: "#94a3b8", cursor: "pointer" }}>
            <X size={20} />
          </button>
        </div>

        <div style={{ display: "grid", gridTemplateColumns: "repeat(4, 1fr)", gap: 8, marginBottom: 12 }}>
          {([
            ["rvc_local", "1. RVC v2 Local (.pth)"],
            ["edge_persona", "2. Edge-TTS Nhanh"],
            ["fish_audio", "3. Fish Audio API"],
            ["gpt_sovits", "4. GPT-SoVITS Local"],
          ] as Array<[VoiceProvider, string]>).map(([val, label]) => (
            <button
              key={val}
              onClick={() => {
                const next = { ...cfg, provider: val };
                setCfg(next);
                handleSave(next);
              }}
              style={{
                padding: "8px 10px", borderRadius: 8, cursor: "pointer", fontSize: 12, fontWeight: 600,
                background: cfg.provider === val ? "#4f46e5" : "#1e293b",
                border: `1px solid ${cfg.provider === val ? "#818cf8" : "#334155"}`,
                color: "#fff",
              }}
            >
              {label}
            </button>
          ))}
        </div>

        <div style={{ marginBottom: 12 }}>
          <label style={{ fontSize: 12, color: "#94a3b8", display: "block", marginBottom: 4 }}>
            Câu nói thử nghiệm (bấm Nghe thử ở bất kỳ nhân vật nào bên dưới):
          </label>
          <input
            value={testText}
            onChange={(e) => setTestText(e.target.value)}
            style={{ width: "100%", padding: "8px 10px", borderRadius: 6, background: "#020617", border: "1px solid #334155", color: "#fff", fontSize: 12.5 }}
          />
        </div>

        {lastTestAudioUrl && (
          <div style={{ marginBottom: 12, background: "#1e293b", padding: "8px 12px", borderRadius: 8, display: "flex", alignItems: "center", gap: 10 }}>
            <span style={{ fontSize: 12, color: "#4ade80", fontWeight: 600 }}>
              {lastEngineUsed ? `Engine: ${lastEngineUsed}` : "Audio vừa tạo:"}
            </span>
            <audio controls src={lastTestAudioUrl} style={{ height: 32, flex: 1 }} />
          </div>
        )}

        <div style={{ display: "flex", flexDirection: "column", gap: 8, marginTop: 10 }}>
          {characters.map((c) => {
            const prof = cfg.characters[c.key] || {
              fish_reference_id: "",
              gpt_sovits_ref_audio: "",
              gpt_sovits_prompt_text: "",
              rvc_f0_up_key: 0,
              rvc_index_rate: 0.68,
            };
            const st = rvcStatus[c.key];
            const isLoading = voiceLoadingKey === c.key;
            return (
              <div key={c.key} style={{ display: "flex", alignItems: "center", gap: 10, background: "#1e293b", padding: "8px 12px", borderRadius: 8 }}>
                <span style={{ width: 90, fontWeight: 700, fontSize: 12, color: c.color }}>{c.stage_name}</span>

                {cfg.provider === "rvc_local" && (
                  <div style={{ flex: 1, display: "flex", alignItems: "center", gap: 10, fontSize: 11.5 }}>
                    <span style={{ display: "flex", alignItems: "center", gap: 4, color: st?.available ? "#4ade80" : "#f87171", minWidth: 165 }}>
                      <CheckCircle2 size={13} />
                      {st?.available ? `${st.folder} (.pth${st.index_file ? " + .index" : ""})` : "Chưa có file .pth"}
                    </span>
                    <label style={{ color: "#94a3b8" }}>
                      Pitch:
                      <input
                        type="number"
                        min={-12}
                        max={12}
                        value={prof.rvc_f0_up_key ?? 0}
                        onChange={(e) => setCfg({
                          ...cfg,
                          characters: { ...cfg.characters, [c.key]: { ...prof, rvc_f0_up_key: Number(e.target.value) } },
                        })}
                        style={{ width: 46, marginLeft: 4, padding: "2px 4px", borderRadius: 4, background: "#0f172a", border: "1px solid #334155", color: "#fff" }}
                      />
                    </label>
                    <label style={{ color: "#94a3b8" }}>
                      Index:
                      <input
                        type="number"
                        step={0.05}
                        min={0}
                        max={1}
                        value={prof.rvc_index_rate ?? 0.68}
                        onChange={(e) => setCfg({
                          ...cfg,
                          characters: { ...cfg.characters, [c.key]: { ...prof, rvc_index_rate: Number(e.target.value) } },
                        })}
                        style={{ width: 52, marginLeft: 4, padding: "2px 4px", borderRadius: 4, background: "#0f172a", border: "1px solid #334155", color: "#fff" }}
                      />
                    </label>
                  </div>
                )}

                {cfg.provider === "edge_persona" && (
                  <span style={{ flex: 1, fontSize: 12, color: "#94a3b8" }}>{c.name} — {c.role}</span>
                )}

                <button
                  onClick={() => onTestVoice(c.key, testText)}
                  disabled={Boolean(voiceLoadingKey)}
                  style={{
                    display: "flex", alignItems: "center", gap: 4,
                    background: isLoading ? "#4f46e5" : "#0f172a",
                    border: "1px solid #334155", color: isLoading ? "#fff" : "#38bdf8",
                    padding: "5px 10px", borderRadius: 6, cursor: voiceLoadingKey ? "wait" : "pointer", fontSize: 11,
                  }}
                >
                  <Volume2 size={13} /> {isLoading ? "Đang tạo..." : "Nghe thử"}
                </button>
              </div>
            );
          })}
        </div>

        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginTop: 16 }}>
          <span style={{ fontSize: 12, color: "#4ade80" }}>{savedMsg}</span>
          <button
            onClick={() => handleSave()}
            disabled={saving}
            style={{ display: "flex", alignItems: "center", gap: 6, background: "#2563eb", border: "none", color: "#fff", padding: "8px 16px", borderRadius: 8, cursor: "pointer", fontSize: 13, fontWeight: 600 }}
          >
            <Save size={15} /> {saving ? "Đang lưu..." : "Lưu Cấu hình"}
          </button>
        </div>
      </div>
    </div>
  );
};
