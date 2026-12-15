"""Multi-Tier Character Voice Synthesis Service (RVC v2 Local, Edge-TTS Persona, Fish Audio, GPT-SoVITS)."""

import asyncio
import base64
import json
from pathlib import Path
from typing import Literal, Optional
import httpx
from pydantic import BaseModel, Field

from app.services.rvc_engine import LocalRVCEngine, scan_local_rvc_models

VOICE_CONFIG_PATH = Path(__file__).resolve().parents[2] / "static" / "voice_config.json"

VoiceProvider = Literal["rvc_local", "edge_persona", "fish_audio", "gpt_sovits"]


class CharacterVoiceProfile(BaseModel):
    fish_reference_id: str = ""
    gpt_sovits_ref_audio: str = ""
    gpt_sovits_prompt_text: str = ""
    rvc_f0_up_key: int = 2
    rvc_index_rate: float = 0.75


def _default_provider() -> VoiceProvider:
    status = scan_local_rvc_models()
    if any(v.get("available") for v in status.values()):
        return "rvc_local"
    return "edge_persona"


class VoiceConfig(BaseModel):
    provider: VoiceProvider = Field(default_factory=_default_provider)
    fish_api_key: str = ""
    gpt_sovits_url: str = "http://127.0.0.1:9880"
    characters: dict[str, CharacterVoiceProfile] = Field(
        default_factory=lambda: {
            "oblivionis": CharacterVoiceProfile(rvc_f0_up_key=3, rvc_index_rate=0.75),
            "doloris": CharacterVoiceProfile(rvc_f0_up_key=2, rvc_index_rate=0.75),
            "mortis": CharacterVoiceProfile(rvc_f0_up_key=1, rvc_index_rate=0.75),
            "timoris": CharacterVoiceProfile(rvc_f0_up_key=-1, rvc_index_rate=0.75),
            "amoris": CharacterVoiceProfile(rvc_f0_up_key=4, rvc_index_rate=0.75),
        }
    )


EDGE_PERSONA_PROFILES = {
    "oblivionis": {"vi": ("vi-VN-HoaiMyNeural", "+4%", "+4Hz"), "en": ("en-US-AvaNeural", "+2%", "+2Hz")},
    "doloris": {"vi": ("vi-VN-HoaiMyNeural", "-3%", "+12Hz"), "en": ("en-US-JennyNeural", "-2%", "+10Hz")},
    "mortis": {"vi": ("vi-VN-HoaiMyNeural", "-12%", "-8Hz"), "en": ("en-US-AriaNeural", "-10%", "-6Hz")},
    "timoris": {"vi": ("vi-VN-HoaiMyNeural", "+0%", "-14Hz"), "en": ("en-US-MichelleNeural", "+0%", "-10Hz")},
    "amoris": {"vi": ("vi-VN-HoaiMyNeural", "+12%", "+20Hz"), "en": ("en-US-AnaNeural", "+10%", "+15Hz")},
}

DEFAULT_ROSTER = ["oblivionis", "doloris", "mortis"]

_current_config = VoiceConfig()
if VOICE_CONFIG_PATH.exists():
    try:
        _current_config = VoiceConfig.model_validate_json(VOICE_CONFIG_PATH.read_text(encoding="utf-8"))
    except Exception:
        pass


def get_voice_config() -> VoiceConfig:
    return _current_config


def save_voice_config(cfg: VoiceConfig) -> VoiceConfig:
    global _current_config
    _current_config = cfg
    VOICE_CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    VOICE_CONFIG_PATH.write_text(cfg.model_dump_json(indent=2), encoding="utf-8")
    return _current_config


async def _generate_base_tts_mp3(text: str, voice: str, rate: str, pitch: str) -> Optional[bytes]:
    """Generate clean MP3 bytes via edge-tts (skipping +0Hz/+0% SSML bugs) with Google Translate TTS fallback."""
    try:
        import edge_tts

        kwargs: dict[str, str] = {}
        if rate and rate not in ("+0%", "0%", "-0%"):
            kwargs["rate"] = rate
        if pitch and pitch not in ("+0Hz", "0Hz", "-0Hz"):
            kwargs["pitch"] = pitch

        communicate = edge_tts.Communicate(text, voice, **kwargs)
        chunks: list[bytes] = []
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                chunks.append(chunk["data"])
        if chunks:
            return b"".join(chunks)
    except Exception:
        import traceback
        traceback.print_exc()

    # Reliable fallback if edge-tts is temporarily rate-limited
    try:
        tl = "vi" if voice.startswith("vi-") else "en"
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.get(
                "https://translate.googleapis.com/translate_tts",
                params={"ie": "UTF-8", "client": "tw-ob", "tl": tl, "q": text[:200]},
                headers={"User-Agent": "Mozilla/5.0"},
            )
            if resp.status_code == 200 and resp.content:
                return resp.content
    except Exception:
        pass
    return None


async def _edge_tts_b64(text: str, char_key: str, language: str) -> tuple[Optional[str], bool]:
    prof = EDGE_PERSONA_PROFILES.get(char_key, EDGE_PERSONA_PROFILES["oblivionis"])
    voice, rate, pitch = prof.get(language, prof["vi"])
    mp3_bytes = await _generate_base_tts_mp3(text, voice, rate, pitch)
    if not mp3_bytes:
        return None, True
    b64 = base64.b64encode(mp3_bytes).decode("ascii")
    return f"data:audio/mp3;base64,{b64}", False


async def _fish_audio_b64(text: str, char_key: str, cfg: VoiceConfig) -> Optional[str]:
    char_prof = cfg.characters.get(char_key)
    if not cfg.fish_api_key or not char_prof or not char_prof.fish_reference_id:
        return None
    try:
        async with httpx.AsyncClient(timeout=20.0) as client:
            resp = await client.post(
                "https://api.fish.audio/v1/tts",
                headers={
                    "Authorization": f"Bearer {cfg.fish_api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "text": text,
                    "reference_id": char_prof.fish_reference_id,
                    "format": "mp3",
                },
            )
            if resp.status_code == 200 and resp.content:
                b64 = base64.b64encode(resp.content).decode("ascii")
                return f"data:audio/mp3;base64,{b64}"
    except Exception:
        pass
    return None


async def _gpt_sovits_b64(text: str, char_key: str, language: str, cfg: VoiceConfig) -> Optional[str]:
    char_prof = cfg.characters.get(char_key)
    if not cfg.gpt_sovits_url or not char_prof or not char_prof.gpt_sovits_ref_audio:
        return None
    try:
        async with httpx.AsyncClient(timeout=25.0) as client:
            resp = await client.post(
                f"{cfg.gpt_sovits_url.rstrip('/')}/tts",
                json={
                    "text": text,
                    "text_lang": "vi" if language == "vi" else "en",
                    "ref_audio_path": char_prof.gpt_sovits_ref_audio,
                    "prompt_text": char_prof.gpt_sovits_prompt_text,
                    "prompt_lang": "ja",
                    "media_type": "wav",
                },
            )
            if resp.status_code == 200 and resp.content:
                b64 = base64.b64encode(resp.content).decode("ascii")
                return f"data:audio/wav;base64,{b64}"
    except Exception:
        pass
    return None


async def synthesize_speech_with_meta(
    text: str,
    judge_index: int = 0,
    language: str = "vi",
    character_key: Optional[str] = None,
) -> tuple[Optional[str], bool, str]:
    """Synthesize speech and return (audio_b64, use_browser_tts_fallback, engine_used)."""
    if not text.strip():
        return None, False, "empty"

    char_key = character_key or DEFAULT_ROSTER[judge_index % len(DEFAULT_ROSTER)]
    cfg = get_voice_config()

    if cfg.provider == "rvc_local":
        prof = EDGE_PERSONA_PROFILES.get(char_key, EDGE_PERSONA_PROFILES["oblivionis"])
        voice, rate, _ = prof.get(language, prof["vi"])
        char_prof = cfg.characters.get(char_key, CharacterVoiceProfile())
        try:
            mp3_bytes = await _generate_base_tts_mp3(text, voice, rate, "")
            if mp3_bytes:
                wav_bytes = await asyncio.to_thread(
                    LocalRVCEngine.get().convert_audio_bytes,
                    mp3_bytes,
                    char_key,
                    char_prof.rvc_f0_up_key,
                    char_prof.rvc_index_rate,
                )
                if wav_bytes:
                    b64 = base64.b64encode(wav_bytes).decode("ascii")
                    st = scan_local_rvc_models().get(char_key, {})
                    pth_name = st.get("pth_file") or f"{char_key}.pth"
                    idx_tag = " + .index" if st.get("index_file") else ""
                    return f"data:audio/wav;base64,{b64}", False, f"RVC v2: {pth_name}{idx_tag}"
        except Exception:
            import traceback
            traceback.print_exc()
    elif cfg.provider == "fish_audio":
        b64 = await _fish_audio_b64(text, char_key, cfg)
        if b64:
            return b64, False, "Fish Audio API"
    elif cfg.provider == "gpt_sovits":
        b64 = await _gpt_sovits_b64(text, char_key, language, cfg)
        if b64:
            return b64, False, "GPT-SoVITS Local"

    b64, fb = await _edge_tts_b64(text, char_key, language)
    return b64, fb, "Edge-TTS Fallback"


async def synthesize_speech_b64(
    text: str,
    judge_index: int = 0,
    language: str = "vi",
    character_key: Optional[str] = None,
) -> tuple[Optional[str], bool]:
    b64, fb, _ = await synthesize_speech_with_meta(text, judge_index, language, character_key)
    return b64, fb
