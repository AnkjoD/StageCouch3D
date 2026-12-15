"""Local RVC v2 Voice Conversion Engine (ContentVec 768 + FAISS .index + PyWorld F0 + VITS)."""

import io
from pathlib import Path
import subprocess
import threading
from typing import Optional
import wave
try:
    import faiss
except ImportError:
    faiss = None
import numpy as np
try:
    import pyworld
except ImportError:
    pyworld = None
import torch
import torch.nn.functional as F

from app.services.rvc_models import SynthesizerTrnMs768NSFsid

VOICES_DIR = Path(__file__).resolve().parents[2] / "voices"

CHAR_TO_VOICE_DIR = {
    "oblivionis": "sakiko",
    "doloris": "uika",
    "mortis": "mutsumi",
    "timoris": "umiri",
    "amoris": "nyamu",
}


def scan_local_rvc_models() -> dict[str, dict]:
    """Scan backend/voices/<char>/ for .pth and .index files."""
    status: dict[str, dict] = {}
    for char_key, folder in CHAR_TO_VOICE_DIR.items():
        d = VOICES_DIR / folder
        pths = sorted(d.glob("*.pth")) if d.exists() else []
        idxs = sorted(d.glob("*.index")) if d.exists() else []
        status[char_key] = {
            "folder": folder,
            "available": len(pths) > 0,
            "pth_file": pths[0].name if pths else None,
            "index_file": idxs[0].name if idxs else None,
            "sr": 40000,
        }
    return status


def _decode_audio_16k(audio_bytes: bytes) -> np.ndarray:
    """Decode MP3/WAV bytes to 16kHz mono float32 numpy array via ffmpeg."""
    proc = subprocess.run(
        ["ffmpeg", "-y", "-i", "pipe:0", "-f", "f32le", "-ac", "1", "-ar", "16000", "pipe:1"],
        input=audio_bytes,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        check=True,
    )
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()


def _encode_wav_bytes(audio: np.ndarray, sample_rate: int = 40000) -> bytes:
    """Serialize float32 [-1, 1] audio to 16-bit PCM WAV bytes."""
    peak = float(np.max(np.abs(audio))) if audio.size else 1.0
    if peak > 1e-5:
        audio = (audio / peak) * 0.90
    pcm16 = (np.clip(audio, -1.0, 1.0) * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


class LocalRVCEngine:
    """Singleton managing ContentVec + per-character RVC v2 models & FAISS indexes."""

    _instance: Optional["LocalRVCEngine"] = None

    def __init__(self) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._hubert = None
        self._models: dict[str, tuple[SynthesizerTrnMs768NSFsid, Optional[faiss.Index], int]] = {}
        self._lock = threading.Lock()

    @classmethod
    def get(cls) -> "LocalRVCEngine":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def _ensure_hubert(self):
        if self._hubert is None:
            from transformers import HubertModel

            try:
                self._hubert = HubertModel.from_pretrained("lengyue233/content-vec-best", local_files_only=True).to(self.device).eval()
            except Exception:
                self._hubert = HubertModel.from_pretrained("lengyue233/content-vec-best").to(self.device).eval()
        return self._hubert

    def _get_character_model(self, char_key: str):
        if char_key in self._models:
            return self._models[char_key]

        folder = CHAR_TO_VOICE_DIR.get(char_key)
        if not folder:
            return None
        d = VOICES_DIR / folder
        pths = sorted(d.glob("*.pth")) if d.exists() else []
        if not pths:
            return None

        ckpt = torch.load(str(pths[0]), map_location="cpu", weights_only=False)
        cfg = ckpt["config"]
        tgt_sr = int(cfg[-1])
        net_g = SynthesizerTrnMs768NSFsid(*cfg)
        net_g.load_state_dict(ckpt["weight"], strict=True)
        net_g.remove_weight_norm()
        net_g.eval().to(self.device)

        faiss_index = None
        idxs = sorted(d.glob("*.index"))
        if idxs:
            try:
                faiss_index = faiss.read_index(str(idxs[0]))
                if hasattr(faiss_index, "make_direct_map"):
                    faiss_index.make_direct_map()
                if hasattr(faiss_index, "nprobe"):
                    faiss_index.nprobe = min(8, getattr(faiss_index, "nlist", 8))
            except Exception:
                faiss_index = None

        self._models[char_key] = (net_g, faiss_index, tgt_sr)
        return self._models[char_key]

    def convert_audio_bytes(
        self,
        mp3_bytes: bytes,
        char_key: str,
        f0_up_key: int = 0,
        index_rate: float = 0.68,
    ) -> Optional[bytes]:
        with self._lock:
            return self._convert_audio_bytes_unlocked(mp3_bytes, char_key, f0_up_key, index_rate)

    def _convert_audio_bytes_unlocked(
        self,
        mp3_bytes: bytes,
        char_key: str,
        f0_up_key: int = 0,
        index_rate: float = 0.68,
    ) -> Optional[bytes]:
        if faiss is None or pyworld is None:
            return None
        bundle = self._get_character_model(char_key)
        if bundle is None:
            return None
        net_g, faiss_index, tgt_sr = bundle
        hubert = self._ensure_hubert()

        audio_16k = _decode_audio_16k(mp3_bytes)
        if audio_16k.size < 320:
            return None

        # 1. Extract 768-dim ContentVec features (50fps)
        wav_tensor = torch.from_numpy(audio_16k).unsqueeze(0).to(self.device)
        with torch.no_grad():
            feats = hubert(wav_tensor).last_hidden_state  # (1, T_50, 768)

        # 2. FAISS k-NN .index retrieval blending
        if faiss_index is not None and index_rate > 0.0:
            try:
                npy = feats[0].cpu().numpy().astype(np.float32)
                k = min(8, faiss_index.ntotal) if faiss_index.ntotal > 0 else 0
                if k > 0:
                    score, ix = faiss_index.search(npy, k=k)
                    reconstructed = np.zeros_like(npy)
                    for row_i in range(npy.shape[0]):
                        valid = ix[row_i] >= 0
                        if not np.any(valid):
                            reconstructed[row_i] = npy[row_i]
                            continue
                        v_ix = ix[row_i][valid]
                        v_w = np.square(1.0 / np.maximum(score[row_i][valid], 1e-6))
                        v_w /= np.sum(v_w)
                        vecs = np.stack([faiss_index.reconstruct(int(idx)) for idx in v_ix], axis=0)
                        reconstructed[row_i] = np.sum(vecs * v_w[:, None], axis=0)
                    blended = index_rate * reconstructed + (1.0 - index_rate) * npy
                    feats = torch.from_numpy(blended).unsqueeze(0).to(self.device)
            except Exception:
                import traceback
                traceback.print_exc()

        # 3. Upsample 2x to 100fps (10ms hop)
        feats = F.interpolate(feats.permute(0, 2, 1), scale_factor=2, mode="nearest").permute(0, 2, 1)

        # 4. Extract 10ms-hop F0 via PyWorld dio + stonemask
        f0, t_axis = pyworld.dio(audio_16k.astype(np.float64), 16000, frame_period=10.0)
        f0 = pyworld.stonemask(audio_16k.astype(np.float64), f0, t_axis, 16000)
        f0 = f0 * (2.0 ** (f0_up_key / 12.0))

        # Mel-scale quantization for coarse pitch (1..255)
        f0_mel = 1127.0 * np.log(1.0 + f0 / 700.0)
        f0_mel_min = 1127.0 * np.log(1.0 + 50.0 / 700.0)
        f0_mel_max = 1127.0 * np.log(1.0 + 1100.0 / 700.0)
        f0_mel[f0_mel > 0] = (f0_mel[f0_mel > 0] - f0_mel_min) * 254.0 / (f0_mel_max - f0_mel_min) + 1.0
        f0_mel[f0_mel <= 1] = 1.0
        f0_mel[f0_mel > 255] = 255.0
        pitch_coarse = np.rint(f0_mel).astype(np.int64)

        p_len = min(feats.shape[1], pitch_coarse.shape[0])
        feats = feats[:, :p_len, :]
        pitch_t = torch.from_numpy(pitch_coarse[:p_len]).unsqueeze(0).to(self.device)
        pitchf_t = torch.from_numpy(f0[:p_len].astype(np.float32)).unsqueeze(0).to(self.device)
        lengths_t = torch.LongTensor([p_len]).to(self.device)
        sid_t = torch.LongTensor([0]).to(self.device)

        with torch.no_grad():
            out_audio = net_g.infer(feats, lengths_t, pitch_t, pitchf_t, sid_t)[0, 0].cpu().numpy()

        return _encode_wav_bytes(out_audio, sample_rate=tgt_sr)
