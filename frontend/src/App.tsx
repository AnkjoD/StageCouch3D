import { useEffect, useRef, useState } from "react";
import {
  Activity,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  CheckCircle2,
  Eye,
  EyeOff,
  FileText,
  Film,
  History,
  Layers,
  Loader2,
  LogOut,
  Mic,
  MicOff,
  Play,
  Sparkles,
  User,
  UserCheck,
  Users,
  Video,
} from "lucide-react";
import {
  API_BASE,
  answerDefenseQuestion,
  connectSessionWS,
  createSession,
  fetchCurrentUser,
  fetchLive2DCharacters,
  fetchRealTalkSamples,
  fetchResearchMetrics,
  fetchSavedReport,
  fetchSessionHistory,
  finalizeSession,
  float32ToInt16Base64,
  initRealTalkSession,
  loginUser,
  registerUser,
  setAuthToken,
  simulateSession,
  testCharacterVoice,
  updateSessionRoster,
} from "./api/client";
import { AveMujicaLive2DStage } from "./components/AveMujicaLive2DStage";
import { LiveTelemetryPanel } from "./components/LiveTelemetryPanel";
import { PostSessionReport } from "./components/PostSessionReport";
import { ResearchMetricsModal } from "./components/ResearchMetricsModal";
import { Stage3DCanvas } from "./components/Stage3DCanvas";
import { VoiceConfigModal } from "./components/VoiceConfigModal";
import type { DefenseQuestion, Live2DCharacterInfo, LiveTelemetry, RealTalkSample, SessionHistoryItem, SessionMode, SessionReport, UserInfo } from "./types";

export function App() {
  const [mode, setMode] = useState<SessionMode>("defense_hall");
  const [stageType, setStageType] = useState<"ave_mujica_live2d" | "three_vrm_3d">("ave_mujica_live2d");
  const [introTrigger, setIntroTrigger] = useState(1);
  const [characters, setCharacters] = useState<Live2DCharacterInfo[]>([]);
  const [roster, setRoster] = useState<string[]>(["oblivionis", "doloris", "mortis", "timoris", "amoris"]);
  const [voiceOpen, setVoiceOpen] = useState(false);
  const [openMenu, setOpenMenu] = useState<"roster" | "demo" | "videos" | null>(null);
  const [maskOn, setMaskOn] = useState(false);
  const [showTelemetryDrawer, setShowTelemetryDrawer] = useState(false);
  const [isGrading, setIsGrading] = useState(false);
  const [gradingText, setGradingText] = useState("Đang chấm điểm & dựng đồ thị...");
  const [uploadedSlidesFile, setUploadedSlidesFile] = useState<File | null>(null);
  const [uploadedReportFile, setUploadedReportFile] = useState<File | null>(null);
  const [hasReportLoaded, setHasReportLoaded] = useState(false);
  const [slidePreviewOpen, setSlidePreviewOpen] = useState(false);
  const reportSectionRef = useRef<HTMLDivElement | null>(null);
  const slideChannelRef = useRef<BroadcastChannel | null>(null);
  const slideUrlsRef = useRef<string[]>([]);
  const [sessionId, setSessionId] = useState<string | null>(null);
  const [slideUrls, setSlideUrls] = useState<string[]>([]);
  const [slideIdx, setSlideIdx] = useState(0);
  const [slideWarnings, setSlideWarnings] = useState<string[]>([]);
  const [telemetry, setTelemetry] = useState<LiveTelemetry | null>(null);
  const [report, setReport] = useState<SessionReport | null>(null);
  const [isRecording, setIsRecording] = useState(false);
  const [vrmFile] = useState<File | null>(null);
  const [speakingJudgeIndex, setSpeakingJudgeIndex] = useState<number | null>(null);
  const [mouthOpenValue, setMouthOpenValue] = useState(0);
  const [researchOpen, setResearchOpen] = useState(false);
  const [researchMetrics, setResearchMetrics] = useState<Record<string, unknown>>({});
  const [voiceLoadingKey, setVoiceLoadingKey] = useState<string | null>(null);
  const [lastTestAudioUrl, setLastTestAudioUrl] = useState<string | null>(null);
  const [lastEngineUsed, setLastEngineUsed] = useState<string>("");
  const [statusMsg, setStatusMsg] = useState("Sẵn sàng: Bấm 'Nạp Đề tài Mẫu IUH' hoặc tải PDF của bạn.");
  const [currentUser, setCurrentUser] = useState<UserInfo | null>(null);
  const [authOpen, setAuthOpen] = useState(false);
  const [authTab, setAuthTab] = useState<"login" | "register">("login");
  const [authUsername, setAuthUsername] = useState("");
  const [authPassword, setAuthPassword] = useState("");
  const [authDisplayName, setAuthDisplayName] = useState("");
  const [authError, setAuthError] = useState<string | null>(null);
  const [authBusy, setAuthBusy] = useState(false);
  const [historyOpen, setHistoryOpen] = useState(false);
  const [historyItems, setHistoryItems] = useState<SessionHistoryItem[]>([]);

  const wsRef = useRef<WebSocket | null>(null);
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const frameTimerRef = useRef<number | null>(null);
  const audioCtxRef = useRef<AudioContext | null>(null);
  const playbackCtxRef = useRef<AudioContext | null>(null);
  const activeSourceRef = useRef<AudioBufferSourceNode | null>(null);

  const unlockPlaybackAudio = () => {
    if (!playbackCtxRef.current) {
      const AC = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
      playbackCtxRef.current = new AC();
    }
    if (playbackCtxRef.current.state === "suspended") {
      playbackCtxRef.current.resume().catch(() => {});
    }
  };

  useEffect(() => {
    fetchResearchMetrics().then(setResearchMetrics).catch(() => {});
    fetchLive2DCharacters().then(setCharacters).catch(() => {});
    fetchCurrentUser()
      .then((u) => {
        setCurrentUser(u);
        return fetchSessionHistory();
      })
      .then(setHistoryItems)
      .catch(() => {});
  }, []);

  const [realTalkSamples, setRealTalkSamples] = useState<RealTalkSample[]>([]);

  useEffect(() => {
    fetchRealTalkSamples().then(setRealTalkSamples).catch(() => {});
  }, []);

  useEffect(() => {
    if (report) {
      fetchSessionHistory().then(setHistoryItems).catch(() => {});
    }
  }, [report?.session_id]);

  const handleAuthSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setAuthError(null);
    setAuthBusy(true);
    try {
      const res =
        authTab === "login"
          ? await loginUser(authUsername, authPassword)
          : await registerUser(authUsername, authPassword, authDisplayName);
      setCurrentUser(res.user);
      setAuthOpen(false);
      setAuthPassword("");
      const items = await fetchSessionHistory();
      setHistoryItems(items);
    } catch (err) {
      setAuthError(err instanceof Error ? err.message : "Lỗi xác thực");
    } finally {
      setAuthBusy(false);
    }
  };

  const handleDemoStudentLogin = async () => {
    setAuthError(null);
    setAuthBusy(true);
    try {
      const res = await loginUser("student1", "123456");
      setCurrentUser(res.user);
      setAuthOpen(false);
      const items = await fetchSessionHistory();
      setHistoryItems(items);
    } catch (err) {
      setAuthError(err instanceof Error ? err.message : "Không thể đăng nhập Demo");
    } finally {
      setAuthBusy(false);
    }
  };

  const handleLogout = () => {
    setAuthToken(null);
    setCurrentUser(null);
    fetchSessionHistory().then(setHistoryItems).catch(() => {});
  };

  const handleOpenSavedReport = async (sid: string) => {
    try {
      const saved = await fetchSavedReport(sid);
      setReport(saved);
      setHistoryOpen(false);
      setTimeout(() => reportSectionRef.current?.scrollIntoView({ behavior: "smooth" }), 120);
    } catch {
      setStatusMsg("Không tải được báo cáo đã lưu.");
    }
  };

  const handleRosterChange = (nextRoster: string[]) => {
    setRoster(nextRoster);
    if (sessionId) {
      updateSessionRoster(sessionId, nextRoster).catch(() => {});
    }
  };

  const handleTestVoice = async (charKey: string, customText?: string) => {
    unlockPlaybackAudio();
    const info = characters.find((c) => c.key === charKey);
    const slotIdx = roster.indexOf(charKey);
    const text = (customText || "").trim() || `Xin chào, tôi là ${info?.stage_name || charKey}. Hãy trình bày rõ số liệu thực nghiệm của bạn.`;
    setVoiceLoadingKey(charKey);
    setStatusMsg(`⏳ Đang tạo giọng RVC cho ${info?.stage_name || charKey} (~2–4s)...`);
    try {
      const res = await testCharacterVoice(charKey, text);
      if (res.audio_b64) setLastTestAudioUrl(res.audio_b64);
      if (res.engine_used) setLastEngineUsed(res.engine_used);
      setStatusMsg(`🔊 Đang phát ${info?.stage_name || charKey} [${res.engine_used || "TTS"}]`);
      await playJudgeAudio({
        question_id: "test",
        judge_index: slotIdx >= 0 ? slotIdx : 0,
        judge_role: info?.role || "",
        question_text: text,
        target_issue: "TEST",
        audio_b64: res.audio_b64,
        use_browser_tts_fallback: res.use_browser_tts_fallback,
      });
    } catch {
      setStatusMsg("Lỗi tạo giọng RVC — hãy kiểm tra Backend cổng 8000.");
    } finally {
      setVoiceLoadingKey(null);
    }
  };

  const initSession = async (opts: { useSample?: boolean; slidesPdf?: File | null; reportPdf?: File | null }) => {
    if (isGrading) return;
    setIsGrading(true);
    setGradingText("Đang đọc & mã hóa Slide / Báo cáo PDF...");
    setStatusMsg("Đang khởi tạo phiên & phân tích PDF...");
    setReport(null);
    setTelemetry(null);
    try {
      const res = await createSession({ mode, language: "vi", ...opts });
      setSessionId(res.session_id);
      setSlideUrls(res.slide_urls.map((u) => `${API_BASE}${u}`));
      setSlideIdx(0);
      setSlideWarnings(res.slide_warnings);
      setHasReportLoaded(Boolean(res.has_report));

      if (wsRef.current) wsRef.current.close();
      wsRef.current = connectSessionWS(res.session_id, (t) => setTelemetry(t));
      setStatusMsg(`Đã nạp ${res.slide_count} slide. Sẵn sàng nói hoặc chạy thử!`);
    } finally {
      setIsGrading(false);
    }
  };

  useEffect(() => {
    const ch = new BroadcastChannel("stagecoach-slide-sync");
    slideChannelRef.current = ch;
    ch.onmessage = (ev) => {
      if (ev.data?.type === "set_slide" && typeof ev.data.slideIdx === "number") {
        const nextIdx = ev.data.slideIdx;
        if (nextIdx >= 0 && nextIdx < slideUrlsRef.current.length) {
          setSlideIdx(nextIdx);
          if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
            wsRef.current.send(JSON.stringify({ type: "slide_change", slide_idx: nextIdx }));
          }
        }
      }
    };
    return () => ch.close();
  }, []);

  useEffect(() => {
    slideUrlsRef.current = slideUrls;
    slideChannelRef.current?.postMessage({
      type: "sync_slides",
      slideUrls,
      slideIdx,
    });
    const pw = (window as unknown as { __scPopoutWin?: Window | null }).__scPopoutWin;
    if (pw && !pw.closed) {
      const img = pw.document.getElementById("slide-img") as HTMLImageElement | null;
      const counter = pw.document.getElementById("counter");
      if (img && counter) {
        if (!slideUrls.length) {
          img.style.display = "none";
          counter.textContent = "Chưa có Slide";
        } else {
          img.style.display = "block";
          img.src = slideUrls[slideIdx] || "";
          counter.textContent = `${slideIdx + 1} / ${slideUrls.length}`;
        }
      }
    }
  }, [slideUrls, slideIdx]);

  const openPopoutSlideTab = () => {
    const win = window.open("", "StageCoachSlidePresenter", "width=1100,height=760");
    if (!win) return;
    (window as unknown as { __scPopoutWin?: Window | null }).__scPopoutWin = win;
    win.document.open();
    win.document.write(`<!doctype html>
<html lang="vi">
<head>
  <meta charset="UTF-8" />
  <title>StageCoach — Trình chiếu Slide</title>
  <style>
    * { box-sizing: border-box; }
    body { margin: 0; background: #070605; color: #faf6ee; font-family: system-ui, sans-serif; height: 100vh; display: flex; flex-direction: column; align-items: center; justify-content: center; overflow: hidden; }
    img { max-width: 96vw; max-height: calc(100vh - 76px); object-fit: contain; border-radius: 10px; box-shadow: 0 20px 60px rgba(0,0,0,0.75); }
    .bar { position: fixed; bottom: 16px; display: flex; align-items: center; gap: 14px; padding: 8px 18px; border-radius: 999px; background: rgba(20,16,12,0.75); backdrop-filter: blur(18px); border: 1px solid rgba(232,196,114,0.35); }
    button { background: transparent; border: 1px solid rgba(232,196,114,0.35); color: #faf6ee; padding: 5px 12px; border-radius: 999px; cursor: pointer; font-weight: 600; }
    button:hover { background: rgba(232,196,114,0.2); }
  </style>
</head>
<body>
  <img id="slide-img" alt="Slide" />
  <div class="bar">
    <button id="prev">← Trước</button>
    <span id="counter">0 / 0</span>
    <button id="next">Sau →</button>
  </div>
</body>
</html>`);
    win.document.close();

    const renderPopout = (idxToShow: number) => {
      const urls = slideUrlsRef.current;
      const img = win.document.getElementById("slide-img") as HTMLImageElement | null;
      const counter = win.document.getElementById("counter");
      if (!img || !counter) return;
      if (!urls.length) {
        img.style.display = "none";
        counter.textContent = "Chưa có Slide";
        return;
      }
      img.style.display = "block";
      img.src = urls[idxToShow] || "";
      counter.textContent = `${idxToShow + 1} / ${urls.length}`;
    };

    renderPopout(slideIdx);
    let cur = slideIdx;
    const go = (next: number) => {
      if (next < 0 || next >= slideUrlsRef.current.length) return;
      cur = next;
      renderPopout(cur);
      changeSlide(cur);
    };
    const prevBtn = win.document.getElementById("prev");
    const nextBtn = win.document.getElementById("next");
    if (prevBtn) prevBtn.onclick = () => go(cur - 1);
    if (nextBtn) nextBtn.onclick = () => go(cur + 1);
    win.addEventListener("keydown", (e) => {
      if (e.key === "ArrowLeft") go(cur - 1);
      if (e.key === "ArrowRight" || e.key === " ") go(cur + 1);
    });
  };

  const changeSlide = (nextIdx: number) => {
    if (nextIdx < 0 || nextIdx >= slideUrls.length) return;
    setSlideIdx(nextIdx);
    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify({ type: "slide_change", slide_idx: nextIdx }));
    }
  };

  const startLiveRehearsal = async () => {
    if (!sessionId) {
      await initSession({ useSample: true });
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true, video: true });
      streamRef.current = stream;
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
      }

      const audioCtx = new AudioContext({ sampleRate: 16000 });
      audioCtxRef.current = audioCtx;
      const source = audioCtx.createMediaStreamSource(stream);
      const processor = audioCtx.createScriptProcessor(4096, 1, 1);
      let pcmBuffer: number[] = [];

      processor.onaudioprocess = (ev) => {
        const input = ev.inputBuffer.getChannelData(0);
        for (let i = 0; i < input.length; i++) pcmBuffer.push(input[i]);
        if (pcmBuffer.length >= 16000 * 2) {
          const chunk = new Float32Array(pcmBuffer.splice(0, 16000 * 2));
          if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
            wsRef.current.send(JSON.stringify({
              type: "audio_pcm",
              pcm_b64: float32ToInt16Base64(chunk),
              sample_rate: 16000,
            }));
          }
        }
      };
      source.connect(processor);
      processor.connect(audioCtx.destination);

      const canvas = document.createElement("canvas");
      canvas.width = 320;
      canvas.height = 240;
      const ctx = canvas.getContext("2d");

      frameTimerRef.current = window.setInterval(() => {
        if (videoRef.current && ctx && wsRef.current?.readyState === WebSocket.OPEN) {
          ctx.drawImage(videoRef.current, 0, 0, 320, 240);
          const jpegB64 = canvas.toDataURL("image/jpeg", 0.65);
          wsRef.current.send(JSON.stringify({ type: "video_frame", jpeg_b64: jpegB64 }));
        }
      }, 300);

      setIsRecording(true);
      setStatusMsg("Đang ghi hình & phân tích trực tiếp...");
    } catch {
      setStatusMsg("Không truy cập được Mic/Webcam — bạn có thể dùng nút Chạy Demo bên dưới!");
    }
  };

  const stopLiveRehearsal = async (explicitSessionId?: string) => {
    if (isGrading) return;
    if (frameTimerRef.current) clearInterval(frameTimerRef.current);
    streamRef.current?.getTracks().forEach((t) => t.stop());
    audioCtxRef.current?.close();
    if (videoRef.current) {
      videoRef.current.pause();
      videoRef.current.muted = true;
      videoRef.current.onended = null;
    }
    setIsRecording(false);
    const activeSid = explicitSessionId || sessionId;
    if (activeSid) {
      setIsGrading(true);
      setGradingText("Đang chấm điểm & tổng hợp Đồ thị Phản biện...");
      setStatusMsg("Đang chấm điểm...");
      try {
        const rep = await finalizeSession(activeSid);
        setReport(rep);
        setStatusMsg("Đã chấm xong! Xem kết quả bên dưới.");
        setTimeout(() => reportSectionRef.current?.scrollIntoView({ behavior: "smooth", block: "start" }), 120);
      } finally {
        setIsGrading(false);
      }
    }
  };

  const runSimulation = async (scenario: "good_defense" | "parrot_and_bs") => {
    if (isGrading) return;
    setIsGrading(true);
    setGradingText(scenario === "good_defense" ? "Đang chạy mô phỏng Bài bảo vệ Tốt..." : "Đang chạy mô phỏng Bắt lỗi Đọc vẹt & Sai số...");
    try {
      let sid = sessionId;
      if (!sid) {
        const res = await createSession({ mode, language: "vi", useSample: true });
        sid = res.session_id;
        setSessionId(sid);
        setSlideUrls(res.slide_urls.map((u) => `${API_BASE}${u}`));
        setSlideIdx(3);
      }
      setStatusMsg("Đang chạy mô phỏng thuật toán & chấm điểm...");
      const rep = await simulateSession(sid, scenario);
      setReport(rep);
      setStatusMsg(scenario === "good_defense" ? "Đã chấm xong Demo Tốt!" : "Đã chấm xong Demo Bắt lỗi!");
      setTimeout(() => reportSectionRef.current?.scrollIntoView({ behavior: "smooth", block: "start" }), 120);
    } finally {
      setIsGrading(false);
    }
  };

  const startVideoStreamRehearsal = async (videoSrcUrl: string, totalSlidesCount: number, activeSessionId?: string) => {
    if (frameTimerRef.current) clearInterval(frameTimerRef.current);
    streamRef.current?.getTracks().forEach((t) => t.stop());
    audioCtxRef.current?.close();

    const vid = videoRef.current;
    if (!vid) return;
    vid.srcObject = null;
    vid.crossOrigin = "anonymous";
    vid.src = videoSrcUrl;
    vid.muted = false;
    await vid.play();

    const capVid = vid as HTMLVideoElement & {
      captureStream?: () => MediaStream;
      mozCaptureStream?: () => MediaStream;
    };
    const stream = capVid.captureStream?.() || capVid.mozCaptureStream?.();
    if (stream && stream.getAudioTracks().length > 0) {
      streamRef.current = stream;
      const audioCtx = new AudioContext({ sampleRate: 16000 });
      audioCtxRef.current = audioCtx;
      const source = audioCtx.createMediaStreamSource(stream);
      const processor = audioCtx.createScriptProcessor(4096, 1, 1);
      const silentGain = audioCtx.createGain();
      silentGain.gain.value = 0;
      let pcmBuffer: number[] = [];

      processor.onaudioprocess = (ev) => {
        const input = ev.inputBuffer.getChannelData(0);
        for (let i = 0; i < input.length; i++) pcmBuffer.push(input[i]);
        if (pcmBuffer.length >= 16000 * 2) {
          const chunk = new Float32Array(pcmBuffer.splice(0, 16000 * 2));
          if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
            wsRef.current.send(JSON.stringify({
              type: "audio_pcm",
              pcm_b64: float32ToInt16Base64(chunk),
              sample_rate: 16000,
            }));
          }
        }
      };
      source.connect(processor);
      processor.connect(silentGain);
      silentGain.connect(audioCtx.destination);
    }

    const canvas = document.createElement("canvas");
    canvas.width = 640;
    canvas.height = 360;
    const ctx = canvas.getContext("2d");

    frameTimerRef.current = window.setInterval(() => {
      if (!vid.paused && !vid.ended && ctx && wsRef.current?.readyState === WebSocket.OPEN) {
        ctx.drawImage(vid, 0, 0, 640, 360);
        const jpegB64 = canvas.toDataURL("image/jpeg", 0.7);
        wsRef.current.send(JSON.stringify({ type: "video_frame", jpeg_b64: jpegB64 }));

        if (totalSlidesCount > 1 && vid.duration > 0) {
          const nextIdx = Math.min(
            totalSlidesCount - 1,
            Math.floor((vid.currentTime / vid.duration) * totalSlidesCount),
          );
          setSlideIdx((prev) => {
            if (prev !== nextIdx && wsRef.current?.readyState === WebSocket.OPEN) {
              wsRef.current.send(JSON.stringify({ type: "slide_change", slide_idx: nextIdx }));
            }
            return nextIdx;
          });
        }
      }
    }, 500);

    vid.onended = () => {
      stopLiveRehearsal(activeSessionId);
    };
    setIsRecording(true);
    setStatusMsg("🎬 Đang phát Video & chấm điểm Live qua WebSocket (nhấn 'Kết thúc & Chấm điểm' bất kỳ lúc nào)...");
  };

  const runRealFosdemSample = async (sample?: RealTalkSample) => {
    if (isGrading) return;
    const chosen = sample || realTalkSamples[0];
    const sampleId = chosen?.id;
    const label = chosen?.title || "FOSDEM 2025";
    setIsGrading(true);
    setGradingText(`Đang nạp ${chosen?.slide_count ?? 5} slide (${label}) & kết nối luồng video...`);
    setStatusMsg(`Đang nạp slide (${label}) & kết nối WebSocket...`);
    setReport(null);
    setTelemetry(null);
    try {
      const res = await initRealTalkSession(sampleId);
      setSessionId(res.session_id);
      setSlideUrls(res.slide_urls.map((u) => `${API_BASE}${u}`));
      setSlideIdx(0);
      setSlideWarnings(res.slide_warnings || []);

      if (wsRef.current) wsRef.current.close();
      await new Promise<void>((resolve) => {
        const ws = connectSessionWS(res.session_id, (t) => setTelemetry(t));
        wsRef.current = ws;
        ws.onopen = () => resolve();
        setTimeout(() => resolve(), 1500);
      });

      const videoUrl = chosen ? `${API_BASE}${chosen.video_url}` : `${API_BASE}/api/real-talk/video.mp4`;
      await startVideoStreamRehearsal(videoUrl, res.slide_count, res.session_id);
    } catch {
      setStatusMsg("Không phát được video mẫu. Hãy kiểm tra Backend cổng 8000.");
    } finally {
      setIsGrading(false);
    }
  };

  const handleVideoUpload = async (file: File) => {
    if (isGrading) return;
    setIsGrading(true);
    setGradingText(`Đang chuẩn bị phát video "${file.name}"...`);
    try {
      let sid = sessionId;
      let count = slideUrls.length;
      if (!sid) {
        const res = await createSession({ mode, language: "en", useSample: true });
        sid = res.session_id;
        count = res.slide_count;
        setSessionId(sid);
        setSlideUrls(res.slide_urls.map((u) => `${API_BASE}${u}`));
        setSlideIdx(0);
      }
      if (!wsRef.current || wsRef.current.readyState !== WebSocket.OPEN) {
        await new Promise<void>((resolve) => {
          const ws = connectSessionWS(sid!, (t) => setTelemetry(t));
          wsRef.current = ws;
          ws.onopen = () => resolve();
          setTimeout(() => resolve(), 1500);
        });
      }
      const blobUrl = URL.createObjectURL(file);
      await startVideoStreamRehearsal(blobUrl, count || 5, sid!);
    } finally {
      setIsGrading(false);
    }
  };

  const playJudgeAudio = async (q: DefenseQuestion) => {
    unlockPlaybackAudio();
    let audioB64 = q.audio_b64 || null;
    let useFallback = q.use_browser_tts_fallback;

    if (!audioB64 && !useFallback) {
      const charKey = roster[q.judge_index % Math.max(roster.length, 1)] || "oblivionis";
      setStatusMsg(`⏳ Đang tổng hợp giọng ${charKey} cho câu hỏi...`);
      const res = await testCharacterVoice(charKey, q.question_text);
      audioB64 = res.audio_b64 || null;
      useFallback = res.use_browser_tts_fallback;
      q.audio_b64 = audioB64;
    }

    setSpeakingJudgeIndex(q.judge_index);
    if (audioB64 && playbackCtxRef.current) {
      try {
        if (activeSourceRef.current) {
          try { activeSourceRef.current.stop(); } catch {}
        }
        const ctx = playbackCtxRef.current;
        if (ctx.state === "suspended") await ctx.resume();
        const rawB64 = audioB64.split(",")[1] || audioB64;
        const bin = atob(rawB64);
        const bytes = new Uint8Array(bin.length);
        for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
        const audioBuf = await ctx.decodeAudioData(bytes.buffer);

        const src = ctx.createBufferSource();
        src.buffer = audioBuf;
        const analyser = ctx.createAnalyser();
        analyser.fftSize = 64;
        src.connect(analyser);
        analyser.connect(ctx.destination);
        activeSourceRef.current = src;

        const data = new Uint8Array(analyser.frequencyBinCount);
        let raf = 0;
        const tick = () => {
          analyser.getByteFrequencyData(data);
          const avg = data.reduce((a, b) => a + b, 0) / data.length;
          setMouthOpenValue(Math.min(1, avg / 75));
          raf = requestAnimationFrame(tick);
        };
        src.onended = () => {
          cancelAnimationFrame(raf);
          setMouthOpenValue(0);
          setSpeakingJudgeIndex(null);
          activeSourceRef.current = null;
        };
        tick();
        src.start(0);
        return;
      } catch {
        setSpeakingJudgeIndex(null);
      }
    }
    if (useFallback && "speechSynthesis" in window) {
      const u = new SpeechSynthesisUtterance(q.question_text);
      u.lang = "vi-VN";
      u.onend = () => {
        setMouthOpenValue(0);
        setSpeakingJudgeIndex(null);
      };
      setMouthOpenValue(0.5);
      window.speechSynthesis.speak(u);
    } else {
      setSpeakingJudgeIndex(null);
    }
  };

  const engPct = telemetry ? Math.round(telemetry.engagement * 100) : 72;
  const wpmVal = telemetry?.delivery.wpm ?? 0;
  const f0Pct = telemetry ? Math.round(telemetry.delivery.pitch_expressiveness * 100) : 50;
  const liveCaption = telemetry?.transcript_chunk
    ? telemetry.transcript_chunk.slice(0, 48) + (telemetry.transcript_chunk.length > 48 ? "..." : "")
    : statusMsg.slice(0, 48) + (statusMsg.length > 48 ? "..." : "");

  return (
    <div style={{ minHeight: "100vh", color: "var(--text-primary)", fontFamily: "var(--font-sans)", position: "relative" }}>
      {/* Click-outside backdrop for Air popovers */}
      {openMenu && (
        <div
          onClick={() => setOpenMenu(null)}
          style={{ position: "fixed", inset: 0, zIndex: 38 }}
        />
      )}

      {/* Air-Style Floating Top Navigation (Zero background bar) */}
      <header
        style={{
          position: "fixed",
          top: 0,
          left: 0,
          right: 0,
          height: 64,
          padding: "0 28px",
          zIndex: 40,
          display: "flex",
          justifyContent: "space-between",
          alignItems: "center",
          pointerEvents: "none",
        }}
      >
        <div style={{ display: "flex", alignItems: "center", gap: 22, pointerEvents: "auto", position: "relative" }}>
          <span style={{ fontWeight: 700, fontSize: 17, letterSpacing: "-0.03em", color: "#ffffff" }}>
            StageCoach
          </span>

          <button
            onClick={() => setOpenMenu(openMenu === "roster" ? null : "roster")}
            className="air-nav-link"
          >
            Đội hình <ChevronDown size={14} strokeWidth={1.8} />
          </button>

          <button
            onClick={() => setOpenMenu(openMenu === "demo" ? null : "demo")}
            className="air-nav-link"
          >
            Nộp Bài & Tài liệu
            <span
              style={{
                fontSize: 10.5,
                padding: "2px 7px",
                borderRadius: 999,
                background: slideUrls.length > 0 ? "rgba(74, 222, 128, 0.16)" : "rgba(251, 146, 60, 0.18)",
                border: `1px solid ${slideUrls.length > 0 ? "rgba(74, 222, 128, 0.4)" : "rgba(251, 146, 60, 0.45)"}`,
                color: slideUrls.length > 0 ? "#86efac" : "#fdba74",
                fontWeight: 600,
              }}
            >
              {slideUrls.length > 0 ? `${slideUrls.length} slide${hasReportLoaded ? " + BC" : ""}` : "Chưa nộp"}
            </span>
            <ChevronDown size={14} strokeWidth={1.8} />
          </button>

          <button
            onClick={() => { setOpenMenu(null); setResearchOpen(true); }}
            className="air-nav-link"
          >
            Nghiên cứu
          </button>

          <button
            onClick={() => { setOpenMenu(null); setVoiceOpen(true); }}
            className="air-nav-link"
          >
            Giọng nói RVC
          </button>

          <button
            onClick={() => {
              setOpenMenu(null);
              fetchSessionHistory().then(setHistoryItems).catch(() => {});
              setHistoryOpen(true);
            }}
            className="air-nav-link"
          >
            <History size={13} strokeWidth={1.8} />
            Lịch sử ({historyItems.length})
          </button>

          {currentUser ? (
            <div style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
              <span
                className="air-nav-link"
                style={{ color: "#c4b5fd", cursor: "default" }}
                title={`Đang đăng nhập: @${currentUser.username}`}
              >
                <User size={13} strokeWidth={1.8} /> {currentUser.display_name}
              </span>
              <button
                onClick={handleLogout}
                title="Đăng xuất"
                className="air-nav-link"
                style={{ padding: "4px 6px", color: "rgba(253, 164, 175, 0.85)" }}
              >
                <LogOut size={13} strokeWidth={1.8} />
              </button>
            </div>
          ) : (
            <button
              onClick={() => { setOpenMenu(null); setAuthError(null); setAuthOpen(true); }}
              className="air-nav-link"
              style={{ color: "#c4b5fd" }}
            >
              <User size={13} strokeWidth={1.8} /> Đăng nhập
            </button>
          )}

          {/* Popover 1: 5 Judge Seats */}
          {openMenu === "roster" && (
            <div className="air-popover sc-animate-in" style={{ position: "absolute", top: 44, left: 96, width: 370, zIndex: 50 }}>
              <div style={{ fontSize: 11, fontWeight: 700, color: "#e8c472", textTransform: "uppercase", letterSpacing: "0.06em", padding: "4px 10px 8px" }}>
                Đội hình 5 Giám khảo Ave Mujica
              </div>
              {[0, 1, 2, 3, 4].map((slotIdx) => {
                const curKey = roster[slotIdx] || "oblivionis";
                const info = characters.find((c) => c.key === curKey);
                return (
                  <div key={slotIdx} className="air-popover-item" style={{ cursor: "default" }}>
                    <div className="air-popover-icon">
                      <Users size={16} strokeWidth={1.6} />
                    </div>
                    <div style={{ flex: 1, minWidth: 0 }}>
                      <div style={{ fontSize: 13, fontWeight: 600, color: "#faf6ee" }}>
                        Ghế {slotIdx + 1}: {info?.stage_name || curKey}
                      </div>
                      <div style={{ fontSize: 11.5, color: "rgba(250, 246, 238, 0.62)" }}>
                        {info?.role || "Thành viên Hội đồng"}
                      </div>
                    </div>
                    <select
                      value={curKey}
                      onChange={(e) => {
                        const next = [...roster];
                        next[slotIdx] = e.target.value;
                        handleRosterChange(next);
                      }}
                      style={{
                        background: "rgba(232, 196, 114, 0.14)",
                        color: "#f6dfa4",
                        border: "1px solid rgba(232, 196, 114, 0.32)",
                        borderRadius: 999,
                        padding: "4px 10px",
                        fontSize: 11.5,
                        fontWeight: 600,
                        cursor: "pointer",
                      }}
                    >
                      {characters.map((c) => (
                        <option key={c.key} value={c.key} style={{ background: "#14100b", color: "#faf6ee" }}>
                          {c.stage_name}
                        </option>
                      ))}
                    </select>
                  </div>
                );
              })}
            </div>
          )}

          {/* Popover 2: Nộp Bài & Tài liệu */}
          {openMenu === "demo" && (
            <div className="air-popover sc-animate-in" style={{ position: "absolute", top: 44, left: 165, width: 410, zIndex: 50 }}>
              <div style={{ fontSize: 11, fontWeight: 700, color: "#e8c472", textTransform: "uppercase", letterSpacing: "0.06em", padding: "4px 10px 6px" }}>
                Bước 1: Nộp Slide & Báo cáo của bạn
              </div>

              <label className="air-popover-item">
                <div className="air-popover-icon">
                  {uploadedSlidesFile ? <CheckCircle2 size={16} color="#4ade80" /> : <FileText size={16} strokeWidth={1.6} />}
                </div>
                <div style={{ flex: 1 }}>
                  <div style={{ fontSize: 13, fontWeight: 600 }}>
                    {uploadedSlidesFile ? `Slide: ${uploadedSlidesFile.name}` : "Nộp Slide thuyết trình (.pdf)"}
                  </div>
                  <div style={{ fontSize: 11.5, color: "rgba(250, 246, 238, 0.62)" }}>Bắt buộc để lật slide & đo độ khớp lời nói</div>
                </div>
                <input
                  type="file"
                  accept=".pdf"
                  hidden
                  onChange={(e) => {
                    const f = e.target.files?.[0];
                    if (f) {
                      setUploadedSlidesFile(f);
                      setOpenMenu(null);
                      initSession({ slidesPdf: f, reportPdf: uploadedReportFile });
                    }
                  }}
                />
              </label>

              <label className="air-popover-item">
                <div className="air-popover-icon">
                  {uploadedReportFile ? <CheckCircle2 size={16} color="#4ade80" /> : <FileText size={16} strokeWidth={1.6} />}
                </div>
                <div style={{ flex: 1 }}>
                  <div style={{ fontSize: 13, fontWeight: 600 }}>
                    {uploadedReportFile ? `Báo cáo: ${uploadedReportFile.name}` : "Nộp Quyển Báo cáo (.pdf)"}
                  </div>
                  <div style={{ fontSize: 11.5, color: "rgba(250, 246, 238, 0.62)" }}>Để AI đối chiếu bắt lỗi sai số liệu & nội dung</div>
                </div>
                <input
                  type="file"
                  accept=".pdf"
                  hidden
                  onChange={(e) => {
                    const f = e.target.files?.[0];
                    if (f) {
                      setUploadedReportFile(f);
                      setOpenMenu(null);
                      initSession({ slidesPdf: uploadedSlidesFile, reportPdf: f });
                    }
                  }}
                />
              </label>

              <div style={{ fontSize: 11, fontWeight: 700, color: "#e8c472", textTransform: "uppercase", letterSpacing: "0.06em", padding: "10px 10px 4px" }}>
                Hoặc dùng dữ liệu mẫu / Video có sẵn
              </div>

              <button
                className="air-popover-item"
                onClick={() => { setOpenMenu(null); initSession({ useSample: true }); }}
              >
                <div className="air-popover-icon"><Sparkles size={16} strokeWidth={1.6} /></div>
                <div>
                  <div style={{ fontSize: 13, fontWeight: 600 }}>Dùng bộ đề tài mẫu IUH</div>
                  <div style={{ fontSize: 11.5, color: "rgba(250, 246, 238, 0.62)" }}>Nạp sẵn 5 slide & báo cáo mẫu để thử ngay</div>
                </div>
              </button>

              {realTalkSamples.length > 0 ? (
                realTalkSamples.map((s) => (
                  <button
                    key={s.id}
                    className="air-popover-item"
                    onClick={() => { setOpenMenu(null); runRealFosdemSample(s); }}
                  >
                    <div className="air-popover-icon"><Film size={16} strokeWidth={1.6} /></div>
                    <div>
                      <div style={{ fontSize: 13, fontWeight: 600 }}>{s.title}</div>
                      <div style={{ fontSize: 11.5, color: "rgba(250, 246, 238, 0.62)" }}>{s.subtitle}</div>
                    </div>
                  </button>
                ))
              ) : (
                <button
                  className="air-popover-item"
                  onClick={() => { setOpenMenu(null); runRealFosdemSample(); }}
                >
                  <div className="air-popover-icon"><Film size={16} strokeWidth={1.6} /></div>
                  <div>
                    <div style={{ fontSize: 13, fontWeight: 600 }}>Chấm Live hội nghị FOSDEM 2025</div>
                    <div style={{ fontSize: 11.5, color: "rgba(250, 246, 238, 0.62)" }}>Phát video thật, lật 18 slide & chấm trực tiếp</div>
                  </div>
                </button>
              )}

              <label className="air-popover-item">
                <div className="air-popover-icon"><Video size={16} strokeWidth={1.6} /></div>
                <div>
                  <div style={{ fontSize: 13, fontWeight: 600 }}>Phát & chấm file Video (.mp4)</div>
                  <div style={{ fontSize: 11.5, color: "rgba(250, 246, 238, 0.62)" }}>Tải video thuyết trình bất kỳ từ máy</div>
                </div>
                <input
                  type="file"
                  accept="video/*,.mp4,.webm"
                  hidden
                  onChange={(e) => {
                    const f = e.target.files?.[0];
                    if (f) {
                      setOpenMenu(null);
                      handleVideoUpload(f);
                    }
                  }}
                />
              </label>

              <div style={{ borderTop: "1px solid rgba(232, 196, 114, 0.2)", marginTop: 6, paddingTop: 8, display: "flex", alignItems: "center", justifyContent: "space-between", paddingInline: 8 }}>
                <span style={{ fontSize: 11.5, color: "rgba(250, 246, 238, 0.62)", fontWeight: 600 }}>Chấm thử nhanh:</span>
                <div style={{ display: "flex", gap: 6 }}>
                  {slideUrls.length > 0 && (
                    <button
                      onClick={() => { setOpenMenu(null); setSlidePreviewOpen(true); }}
                      style={{ border: "1px solid rgba(255,255,255,0.28)", background: "rgba(255,255,255,0.08)", color: "#faf6ee", borderRadius: 999, padding: "4px 10px", fontSize: 11.5, fontWeight: 600, cursor: "pointer" }}
                    >
                      Xem trước ({slideUrls.length})
                    </button>
                  )}
                  <button
                    disabled={isGrading}
                    onClick={() => { setOpenMenu(null); runSimulation("good_defense"); }}
                    style={{ border: "1px solid rgba(232, 196, 114, 0.35)", background: "rgba(232, 196, 114, 0.14)", color: "#f6dfa4", borderRadius: 999, padding: "4px 10px", fontSize: 11.5, fontWeight: 600, cursor: "pointer" }}
                  >
                    Bài Tốt
                  </button>
                  <button
                    disabled={isGrading}
                    onClick={() => { setOpenMenu(null); runSimulation("parrot_and_bs"); }}
                    style={{ border: "1px solid rgba(251, 113, 133, 0.4)", background: "rgba(190, 18, 60, 0.24)", color: "#fda4af", borderRadius: 999, padding: "4px 10px", fontSize: 11.5, fontWeight: 600, cursor: "pointer" }}
                  >
                    Đọc vẹt & Sai số
                  </button>
                </div>
              </div>
            </div>
          )}
        </div>

        <div style={{ display: "flex", alignItems: "center", gap: 10, pointerEvents: "auto" }}>
          <button
            onClick={() => setStageType(stageType === "ave_mujica_live2d" ? "three_vrm_3d" : "ave_mujica_live2d")}
            className="air-btn-outline"
            title="Chuyển đổi giữa Sân khấu 3D WebGL và Live2D"
          >
            <Layers size={13} strokeWidth={1.8} />
            {stageType === "three_vrm_3d" ? "✨ Live2D" : "🎭 Sân khấu 3D"}
          </button>

          <div style={{ position: "relative" }}>
            <button
              onClick={() => setOpenMenu(openMenu === "videos" ? null : "videos")}
              disabled={isGrading}
              className="air-btn-outline"
            >
              <Play size={13} strokeWidth={1.8} /> Chọn Video Mẫu ({realTalkSamples.length || 3}) <ChevronDown size={13} />
            </button>
            {openMenu === "videos" && (
              <div className="air-popover" style={{ position: "absolute", right: 0, top: "calc(100% + 8px)", width: 340, zIndex: 90 }}>
                <div style={{ fontSize: 11, fontWeight: 700, color: "#e8c472", textTransform: "uppercase", letterSpacing: "0.06em", padding: "6px 10px 4px" }}>
                  Chọn 1 trong {realTalkSamples.length || 3} Video + Slide mẫu
                </div>
                {realTalkSamples.map((s) => (
                  <button
                    key={s.id}
                    className="air-popover-item"
                    onClick={() => { setOpenMenu(null); runRealFosdemSample(s); }}
                  >
                    <div className="air-popover-icon"><Film size={16} strokeWidth={1.6} /></div>
                    <div>
                      <div style={{ fontSize: 13, fontWeight: 600 }}>{s.title}</div>
                      <div style={{ fontSize: 11.5, color: "rgba(250, 246, 238, 0.62)" }}>{s.subtitle}</div>
                    </div>
                  </button>
                ))}
              </div>
            )}
          </div>

          {!isRecording ? (
            <button
              onClick={startLiveRehearsal}
              disabled={isGrading}
              title="Bật Mic & Camera để thuyết trình trực tiếp (tự động nạp bài mẫu nếu bạn chưa nộp PDF)"
              className="air-btn-solid"
            >
              {isGrading ? <Loader2 size={14} className="sc-spin" /> : <Mic size={14} strokeWidth={1.8} />}
              {isGrading ? "Đang chấm bài..." : "Bắt đầu Nói (Mic + Cam)"}
            </button>
          ) : (
            <button
              onClick={() => stopLiveRehearsal()}
              disabled={isGrading}
              className="air-btn-solid"
              style={{ background: "#e11d48", color: "#ffffff" }}
            >
              {isGrading ? <Loader2 size={14} className="sc-spin" /> : <MicOff size={14} strokeWidth={1.8} />}
              {isGrading ? "Đang chấm bài..." : "Nộp bài & Chấm điểm ngay"}
            </button>
          )}
        </div>
      </header>

      {(slideWarnings.length > 0 || isGrading) && (
        <div
          style={{
            position: "fixed",
            top: 72,
            left: "50%",
            transform: "translateX(-50%)",
            zIndex: 45,
            display: "flex",
            flexDirection: "column",
            alignItems: "center",
            gap: 8,
            pointerEvents: "none",
          }}
        >
          {isGrading && (
            <div
              className="air-liquid-pill sc-animate-in"
              style={{
                padding: "10px 22px",
                display: "flex",
                alignItems: "center",
                gap: 10,
                fontSize: 13.5,
                fontWeight: 600,
                color: "#f6dfa4",
              }}
            >
              <Loader2 size={17} className="sc-spin" color="#e8c472" />
              <span>{gradingText}</span>
            </div>
          )}
          {slideWarnings.length > 0 && (
            <div
              className="air-liquid-pill"
              style={{
                padding: "6px 16px",
                fontSize: 12,
                color: "#fef08a",
              }}
            >
              {slideWarnings.join(" | ")}
            </div>
          )}
        </div>
      )}

      {/* Full-Viewport 100vh 3D Stage */}
      <div style={{ position: "relative", width: "100vw", height: "100vh", minHeight: 640, overflow: "hidden" }}>
        {stageType === "ave_mujica_live2d" ? (
          <AveMujicaLive2DStage
            mode={mode}
            characters={characters}
            roster={roster}
            maskOn={maskOn}
            audienceState={telemetry?.audience_state ?? "nodding"}
            slideImageUrl={slideUrls[slideIdx] || null}
            speakingJudgeIndex={speakingJudgeIndex}
            voiceLoadingKey={voiceLoadingKey}
            mouthOpenValue={mouthOpenValue}
            onTestVoice={handleTestVoice}
            onPopoutSlide={openPopoutSlideTab}
            introTrigger={introTrigger}
          />
        ) : (
          <Stage3DCanvas
            mode={mode}
            audienceState={telemetry?.audience_state ?? "nodding"}
            engagement={telemetry?.engagement ?? 0.75}
            slideImageUrl={slideUrls[slideIdx] || null}
            speakingJudgeIndex={speakingJudgeIndex}
            mouthOpenValue={mouthOpenValue}
            vrmFile={vrmFile}
            onPopoutSlide={openPopoutSlideTab}
          />
        )}

        {/* Quick-Start Gothic Glass Card (Shown when no slides loaded yet) */}
        {slideUrls.length === 0 && stageType === "ave_mujica_live2d" && (
          <div
            className="air-wire-card sc-animate-in"
            style={{
              position: "absolute",
              top: 76,
              left: 24,
              width: 292,
              padding: "14px 16px",
              zIndex: 18,
            }}
          >
            <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", marginBottom: 8 }}>
              <span style={{ fontSize: 10.5, fontWeight: 700, letterSpacing: "0.1em", textTransform: "uppercase", color: "#c4b5fd" }}>
                Khởi động nhanh Sân khấu
              </span>
              <span style={{ fontSize: 10, color: "#fda4af", fontWeight: 600 }}>Masquerade</span>
            </div>
            <div style={{ fontSize: 12.5, color: "rgba(248, 245, 255, 0.78)", lineHeight: 1.45, marginBottom: 12 }}>
              Chọn bộ slide mẫu hoặc tải PDF bài báo cáo của bạn để hội đồng Ave Mujica bắt đầu phản biện.
            </div>
            <div style={{ display: "flex", flexDirection: "column", gap: 7 }}>
              <button
                onClick={() => initSession({ useSample: true })}
                disabled={isGrading}
                className="air-btn-solid"
                style={{ width: "100%", justifyContent: "center", padding: "7px 12px", fontSize: 12.5 }}
              >
                <Sparkles size={13} strokeWidth={1.8} /> Nạp Đề tài Mẫu IUH
              </button>
              <div style={{ display: "flex", gap: 7 }}>
                <button
                  onClick={() => runRealFosdemSample()}
                  disabled={isGrading}
                  className="air-btn-outline"
                  style={{ flex: 1, justifyContent: "center", padding: "6px 8px", fontSize: 11.5 }}
                >
                  <Film size={12} /> Video Mẫu VN
                </button>
                <label
                  className="air-btn-outline"
                  style={{ flex: 1, justifyContent: "center", padding: "6px 8px", fontSize: 11.5 }}
                >
                  <FileText size={12} /> Tải Slide PDF
                  <input
                    type="file"
                    accept=".pdf"
                    hidden
                    onChange={(e) => {
                      const f = e.target.files?.[0];
                      if (f) {
                        setUploadedSlidesFile(f);
                        initSession({ slidesPdf: f, reportPdf: uploadedReportFile });
                      }
                    }}
                  />
                </label>
              </div>
            </div>
          </div>
        )}

        {/* Webcam / Video PiP */}
        <video
          ref={videoRef}
          autoPlay
          playsInline
          crossOrigin="anonymous"
          style={{
            position: "absolute",
            right: 72,
            bottom: 86,
            width: 220,
            height: 124,
            borderRadius: 14,
            border: "1px solid rgba(255, 255, 255, 0.4)",
            objectFit: "cover",
            boxShadow: "0 16px 36px rgba(0, 0, 0, 0.5)",
            zIndex: 12,
            display: isRecording ? "block" : "none",
          }}
        />

        {/* Right-Edge Vertical Glass Mini-Rail (4 Icon Buttons) */}
        <div
          className="air-rail"
          style={{ position: "fixed", right: 16, top: "50%", transform: "translateY(-50%)", zIndex: 35 }}
        >
          <button
            onClick={() => setMaskOn((v) => !v)}
            title={maskOn ? "Tháo mặt nạ Ave Mujica" : "Đeo mặt nạ Ave Mujica"}
            className={`air-rail-btn ${maskOn ? "active" : ""}`}
          >
            {maskOn ? <Eye size={16} strokeWidth={1.6} /> : <EyeOff size={16} strokeWidth={1.6} />}
          </button>

          <button
            onClick={() => setMode(mode === "defense_hall" ? "interview_1v1" : "defense_hall")}
            title={mode === "defense_hall" ? "Đang ở Hội đồng 5 người (bấm để đổi 1-1)" : "Đang ở Phỏng vấn 1-1 (bấm để đổi 5 người)"}
            className={`air-rail-btn ${mode === "interview_1v1" ? "active" : ""}`}
          >
            {mode === "defense_hall" ? <Users size={16} strokeWidth={1.6} /> : <UserCheck size={16} strokeWidth={1.6} />}
          </button>

          <button
            onClick={() => setStageType(stageType === "ave_mujica_live2d" ? "three_vrm_3d" : "ave_mujica_live2d")}
            title={stageType === "ave_mujica_live2d" ? "Đổi sang Phòng 3D VRM" : "Đổi sang Sân khấu Ave Mujica"}
            className={`air-rail-btn ${stageType === "three_vrm_3d" ? "active" : ""}`}
          >
            <Layers size={16} strokeWidth={1.6} />
          </button>

          <button
            onClick={() => setShowTelemetryDrawer((v) => !v)}
            title="Bật/Tắt bảng chỉ số AI chi tiết"
            className={`air-rail-btn ${showTelemetryDrawer ? "active" : ""}`}
          >
            <Activity size={16} strokeWidth={1.6} />
          </button>

          {stageType === "ave_mujica_live2d" && (
            <button
              onClick={() => setIntroTrigger((n) => n + 1)}
              title="Diễn lại màn mở màn Ave Mujica (Grand Masquerade)"
              className="air-rail-btn"
            >
              <Sparkles size={16} strokeWidth={1.6} />
            </button>
          )}
        </div>

        {/* Optional Floating Telemetry Drawer (Left-Bottom) */}
        {showTelemetryDrawer && (
          <div style={{ position: "fixed", bottom: 84, left: 24, width: 340, zIndex: 34 }}>
            <LiveTelemetryPanel
              telemetry={telemetry}
              isRecording={isRecording}
              onJumpToSlide={(nextIdx) => {
                setSlideIdx(nextIdx);
                if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
                  wsRef.current.send(JSON.stringify({ type: "slide_change", slide_idx: nextIdx }));
                }
              }}
            />
          </div>
        )}

        {/* Center-Bottom Refractive Water-Droplet Liquid-Glass Capsule (Enlarged & Readable) */}
        <div
          className="air-liquid-pill"
          style={{
            position: "fixed",
            bottom: 20,
            left: "50%",
            transform: "translateX(-50%)",
            zIndex: 35,
            padding: "11px 24px",
            display: "flex",
            alignItems: "center",
            gap: 16,
            maxWidth: "calc(100vw - 40px)",
            whiteSpace: "nowrap",
            borderColor: isRecording || speakingJudgeIndex !== null ? "rgba(244, 63, 94, 0.58)" : undefined,
            boxShadow:
              isRecording || speakingJudgeIndex !== null
                ? "0 16px 42px rgba(0, 0, 0, 0.58), 0 0 26px rgba(225, 29, 72, 0.28)"
                : undefined,
          }}
        >
          {/* 7-Bar Live Voice Equalizer */}
          <div style={{ display: "inline-flex", alignItems: "center", gap: 2.5, height: 18 }} title="Cường độ âm thanh trực tiếp">
            {[0.45, 0.85, 1.0, 0.7, 0.95, 0.6, 0.4].map((w, idx) => {
              const activeLevel =
                speakingJudgeIndex !== null
                  ? Math.max(0.18, mouthOpenValue * w)
                  : isRecording
                    ? Math.max(0.22, (0.35 + (engPct / 100) * 0.65) * w)
                    : 0.18;
              return (
                <span
                  key={idx}
                  style={{
                    width: 2.5,
                    height: `${Math.round(activeLevel * 18)}px`,
                    borderRadius: 99,
                    background:
                      speakingJudgeIndex !== null
                        ? "#fda4af"
                        : isRecording
                          ? "#c4b5fd"
                          : "rgba(196, 181, 253, 0.42)",
                    transition: "height 0.08s ease",
                  }}
                />
              );
            })}
          </div>

          {isRecording && (
            <span style={{ display: "inline-flex", alignItems: "center", gap: 6, fontSize: 12, fontWeight: 700, color: "#fda4af" }}>
              <span className="sc-pulse-dot" style={{ width: 8, height: 8, borderRadius: "50%", background: "#f43f5e" }} />
              ĐANG CHẤM LIVE
            </span>
          )}

          <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
            <button
              onClick={() => changeSlide(slideIdx - 1)}
              disabled={slideIdx <= 0}
              style={{ background: "transparent", border: "none", color: "#fff", cursor: "pointer", padding: 3, display: "inline-flex", opacity: slideIdx <= 0 ? 0.35 : 0.95 }}
            >
              <ChevronLeft size={17} strokeWidth={2} />
            </button>
            <span className="sc-mono" style={{ fontSize: 13.5, fontWeight: 600, color: "#fff", minWidth: 48, textAlign: "center" }}>
              {slideUrls.length > 0 ? `${slideIdx + 1}/${slideUrls.length}` : "0/0"}
            </span>
            <button
              onClick={() => changeSlide(slideIdx + 1)}
              disabled={slideIdx >= slideUrls.length - 1}
              style={{ background: "transparent", border: "none", color: "#fff", cursor: "pointer", padding: 3, display: "inline-flex", opacity: slideIdx >= slideUrls.length - 1 ? 0.35 : 0.95 }}
            >
              <ChevronRight size={17} strokeWidth={2} />
            </button>
          </div>

          <span style={{ width: 1, height: 18, background: "rgba(196, 181, 253, 0.28)" }} />

          <div className="sc-mono" style={{ display: "flex", alignItems: "center", gap: 14, fontSize: 13, color: "#f8f5ff" }}>
            <span>Thu hút <strong style={{ color: "#c4b5fd" }}>{engPct}%</strong></span>
            <span>Tốc độ <strong>{wpmVal}</strong> WPM</span>
            <span>Ngữ điệu <strong>{f0Pct}%</strong></span>
          </div>

          <span style={{ width: 1, height: 18, background: "rgba(196, 181, 253, 0.28)" }} />

          <span style={{ fontSize: 13, color: "rgba(248, 245, 255, 0.9)", overflow: "hidden", textOverflow: "ellipsis", maxWidth: 420 }}>
            {liveCaption}
          </span>
        </div>
      </div>

      {/* Post-Session XAI Report */}
      <div ref={reportSectionRef} style={{ maxWidth: 1380, margin: "0 auto", padding: "24px 24px 56px" }}>
        {report && (
          <PostSessionReport
            report={report}
            onPlayJudgeAudio={playJudgeAudio}
            onSubmitAnswer={(qId, txt) => answerDefenseQuestion(report.session_id, qId, txt)}
          />
        )}
      </div>

      <ResearchMetricsModal open={researchOpen} onClose={() => setResearchOpen(false)} metrics={researchMetrics} />

      {/* Student Auth Modal */}
      {authOpen && (
        <div
          onClick={() => setAuthOpen(false)}
          style={{
            position: "fixed", inset: 0, zIndex: 62, background: "rgba(5, 4, 10, 0.82)",
            backdropFilter: "blur(12px)", display: "flex", alignItems: "center", justifyContent: "center", padding: 20,
          }}
        >
          <div
            onClick={(e) => e.stopPropagation()}
            className="air-popover sc-animate-in"
            style={{ width: "min(400px, 94vw)", padding: 22 }}
          >
            <div style={{ display: "flex", gap: 8, marginBottom: 16 }}>
              <button
                onClick={() => { setAuthTab("login"); setAuthError(null); }}
                className={authTab === "login" ? "air-btn-solid" : "air-btn-outline"}
                style={{ flex: 1, justifyContent: "center" }}
              >
                Đăng nhập
              </button>
              <button
                onClick={() => { setAuthTab("register"); setAuthError(null); }}
                className={authTab === "register" ? "air-btn-solid" : "air-btn-outline"}
                style={{ flex: 1, justifyContent: "center" }}
              >
                Đăng ký Sinh viên
              </button>
            </div>

            <form onSubmit={handleAuthSubmit} style={{ display: "flex", flexDirection: "column", gap: 10 }}>
              <input
                value={authUsername}
                onChange={(e) => setAuthUsername(e.target.value)}
                placeholder="Tên đăng nhập (vd: mssv_an)"
                required
                style={{
                  padding: "10px 12px", borderRadius: 10, border: "1px solid rgba(196, 181, 253, 0.3)",
                  background: "rgba(255,255,255,0.06)", color: "#f8f5ff", fontSize: 13, outline: "none",
                }}
              />
              {authTab === "register" && (
                <input
                  value={authDisplayName}
                  onChange={(e) => setAuthDisplayName(e.target.value)}
                  placeholder="Họ và tên hiển thị"
                  style={{
                    padding: "10px 12px", borderRadius: 10, border: "1px solid rgba(196, 181, 253, 0.3)",
                    background: "rgba(255,255,255,0.06)", color: "#f8f5ff", fontSize: 13, outline: "none",
                  }}
                />
              )}
              <input
                type="password"
                value={authPassword}
                onChange={(e) => setAuthPassword(e.target.value)}
                placeholder="Mật khẩu (>= 4 ký tự)"
                required
                style={{
                  padding: "10px 12px", borderRadius: 10, border: "1px solid rgba(196, 181, 253, 0.3)",
                  background: "rgba(255,255,255,0.06)", color: "#f8f5ff", fontSize: 13, outline: "none",
                }}
              />
              {authError && (
                <div style={{ fontSize: 12, color: "#fda4af", padding: "4px 2px" }}>{authError}</div>
              )}
              <button type="submit" disabled={authBusy} className="air-btn-solid" style={{ justifyContent: "center", marginTop: 4 }}>
                {authBusy ? "Đang xử lý..." : authTab === "login" ? "Đăng nhập" : "Tạo tài khoản"}
              </button>
            </form>

            <div style={{ borderTop: "1px solid rgba(196, 181, 253, 0.2)", marginTop: 14, paddingTop: 12 }}>
              <button
                onClick={handleDemoStudentLogin}
                disabled={authBusy}
                className="air-btn-outline"
                style={{ width: "100%", justifyContent: "center", fontSize: 12 }}
              >
                <Sparkles size={13} /> Vào nhanh tài khoản Demo (student1)
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Saved Session History Modal */}
      {historyOpen && (
        <div
          onClick={() => setHistoryOpen(false)}
          style={{
            position: "fixed", inset: 0, zIndex: 62, background: "rgba(5, 4, 10, 0.82)",
            backdropFilter: "blur(12px)", display: "flex", alignItems: "center", justifyContent: "center", padding: 20,
          }}
        >
          <div
            onClick={(e) => e.stopPropagation()}
            className="air-popover sc-animate-in"
            style={{ width: "min(680px, 94vw)", maxHeight: "82vh", overflowY: "auto", padding: 20 }}
          >
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 14 }}>
              <div>
                <div style={{ fontSize: 16, fontWeight: 700, color: "#f8f5ff" }}>
                  Lịch sử luyện tập & Điểm số ({currentUser ? currentUser.display_name : "Khách"})
                </div>
                <div style={{ fontSize: 12, color: "rgba(240, 234, 255, 0.65)" }}>
                  Lưu bền vững trong SQLite — bấm vào phiên bất kỳ để mở lại toàn bộ báo cáo XAI.
                </div>
              </div>
              <button onClick={() => setHistoryOpen(false)} className="air-btn-outline" style={{ padding: "5px 12px", fontSize: 12 }}>
                Đóng
              </button>
            </div>

            {historyItems.length === 0 ? (
              <div style={{ padding: "26px 12px", textAlign: "center", fontSize: 13, color: "rgba(240, 234, 255, 0.65)" }}>
                Chưa có phiên chấm điểm nào được lưu. Hãy chạy thử hoặc thuyết trình 1 bài để lưu vào Database!
              </div>
            ) : (
              <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
                {historyItems.map((item) => (
                  <div
                    key={item.id}
                    className="sc-3d-card"
                    style={{ padding: "12px 14px", display: "flex", alignItems: "center", justifyContent: "space-between", gap: 12 }}
                  >
                    <div>
                      <div style={{ fontSize: 13.5, fontWeight: 700, color: "#f8f5ff" }}>
                        {item.mode === "defense_hall" ? "Hội đồng 5 người" : "Phỏng vấn 1-1"} •{" "}
                        <span style={{ color: "#c4b5fd" }}>{item.overall_score.toFixed(1)}/100</span>
                      </div>
                      <div className="sc-mono" style={{ fontSize: 11, color: "rgba(240, 234, 255, 0.65)", marginTop: 3 }}>
                        {new Date(item.created_at).toLocaleString("vi-VN")} • Delivery {item.delivery_score.toFixed(0)} | Content {item.content_score.toFixed(0)} • {item.quadrant}
                      </div>
                    </div>
                    <button
                      onClick={() => handleOpenSavedReport(item.id)}
                      className="air-btn-solid"
                      style={{ padding: "6px 12px", fontSize: 12 }}
                    >
                      Xem lại báo cáo
                    </button>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      )}
      {slidePreviewOpen && (
        <div
          onClick={() => setSlidePreviewOpen(false)}
          style={{
            position: "fixed", inset: 0, zIndex: 60, background: "rgba(5, 4, 3, 0.82)",
            backdropFilter: "blur(12px)", display: "flex", alignItems: "center", justifyContent: "center", padding: 24,
          }}
        >
          <div
            onClick={(e) => e.stopPropagation()}
            className="air-popover sc-animate-in"
            style={{ width: "min(920px, 94vw)", maxHeight: "86vh", overflowY: "auto", padding: 20 }}
          >
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 14 }}>
              <div>
                <div style={{ fontSize: 16, fontWeight: 700, color: "#faf6ee" }}>
                  Xem trước toàn bộ Slide đã nộp ({slideUrls.length} trang)
                </div>
                <div style={{ fontSize: 12, color: "rgba(250, 246, 238, 0.65)", marginTop: 2 }}>
                  Bấm vào trang bất kỳ để nhảy tới trang đó • Báo cáo đối chiếu: {hasReportLoaded ? "Đã nạp sẵn sàng" : "Chưa nạp"}
                </div>
              </div>
              <div style={{ display: "flex", gap: 8 }}>
                <button onClick={() => { setSlidePreviewOpen(false); openPopoutSlideTab(); }} className="air-btn-outline" style={{ padding: "6px 12px", fontSize: 12 }}>
                  Mở Tab riêng
                </button>
                <button onClick={() => setSlidePreviewOpen(false)} className="air-btn-solid" style={{ padding: "6px 14px", fontSize: 12 }}>
                  Đóng
                </button>
              </div>
            </div>
            <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fill, minmax(220px, 1fr))", gap: 12 }}>
              {slideUrls.map((url, idx) => (
                <button
                  key={idx}
                  onClick={() => { changeSlide(idx); setSlidePreviewOpen(false); }}
                  style={{
                    padding: 6, borderRadius: 10, cursor: "pointer", textAlign: "left",
                    background: idx === slideIdx ? "rgba(232, 196, 114, 0.18)" : "rgba(255,255,255,0.04)",
                    border: `1.5px solid ${idx === slideIdx ? "#e8c472" : "rgba(255,255,255,0.14)"}`,
                    color: "#faf6ee",
                  }}
                >
                  <img src={url} alt={`Slide ${idx + 1}`} style={{ width: "100%", borderRadius: 6, display: "block" }} />
                  <div className="sc-mono" style={{ fontSize: 11, marginTop: 6, color: idx === slideIdx ? "#f6dfa4" : "rgba(250,246,238,0.75)" }}>
                    Slide {idx + 1} {idx === slideIdx ? "• Đang chọn" : ""}
                  </div>
                </button>
              ))}
            </div>
          </div>
        </div>
      )}
      <VoiceConfigModal
        open={voiceOpen}
        onClose={() => setVoiceOpen(false)}
        characters={characters}
        onTestVoice={handleTestVoice}
        voiceLoadingKey={voiceLoadingKey}
        lastTestAudioUrl={lastTestAudioUrl}
        lastEngineUsed={lastEngineUsed}
      />
    </div>
  );
}

export default App;
