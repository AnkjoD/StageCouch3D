"""Multi-Tier VLM Slide Visual Analyzer (Gemini Vision / Ollama VLM / Local Layout CV + Optional CLIP)."""

from __future__ import annotations

import base64
from dataclasses import dataclass
import io
import json
import os
from typing import Optional
import urllib.request

import cv2
import numpy as np


CHART_KEYWORDS = (
    "chart", "graph", "figure", "fig.", "plot", "diagram", "architecture",
    "biểu đồ", "đồ thị", "sơ đồ", "kiến trúc", "bảng", "kết quả", "accuracy",
)


@dataclass
class SlideVisualAnalysis:
    visual_type: str
    image_count: int
    drawing_count: int
    table_count: int
    whitespace_ratio: float
    visual_caption: str
    vlm_backend: str


class SlideVisualAnalyzer:
    """Analyzes visual elements of rendered slide PNGs (charts, tables, images, whitespace)."""

    _clip_model = None
    _clip_processor = None
    _clip_attempted = False

    @staticmethod
    def _estimate_whitespace_ratio(png_bytes: bytes) -> float:
        if not png_bytes:
            return 0.0
        try:
            arr = np.frombuffer(png_bytes, dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if img is None or img.size == 0:
                return 0.0
            small = cv2.resize(img, (160, 90), interpolation=cv2.INTER_AREA)
            med_color = np.median(small.reshape(-1, 3), axis=0)
            diff = np.linalg.norm(small.astype(np.float32) - med_color.astype(np.float32), axis=2)
            return round(float(np.mean(diff < 18.0)), 2)
        except Exception:
            return 0.0

    @staticmethod
    def _analyze_diagram_structure(png_bytes: bytes) -> dict[str, int]:
        """Detect rectangular diagram blocks and axis/connector lines via OpenCV."""
        if not png_bytes:
            return {"diagram_blocks": 0, "axis_lines": 0}
        try:
            arr = np.frombuffer(png_bytes, dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
            if img is None or img.size == 0:
                return {"diagram_blocks": 0, "axis_lines": 0}
            edges = cv2.Canny(img, 50, 150)
            contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            blocks = 0
            for c in contours:
                x, y, cw, ch = cv2.boundingRect(c)
                if cw >= 32 and ch >= 20 and cw * ch >= 900:
                    blocks += 1
            lines = cv2.HoughLinesP(edges, 1, np.pi / 180.0, threshold=80, minLineLength=60, maxLineGap=10)
            axis_lines = int(len(lines)) if lines is not None else 0
            return {"diagram_blocks": blocks, "axis_lines": axis_lines}
        except Exception:
            return {"diagram_blocks": 0, "axis_lines": 0}

    @staticmethod
    def _classify_visual_type(
        page_text: str,
        image_count: int,
        drawing_count: int,
        table_count: int,
        diagram_blocks: int = 0,
        axis_lines: int = 0,
    ) -> str:
        low = page_text.lower()
        if table_count >= 1:
            return "TABLE_SLIDE"
        if (
            drawing_count >= 18
            or diagram_blocks >= 3
            or (axis_lines >= 4 and (image_count >= 1 or drawing_count >= 2))
            or (image_count >= 1 and any(k in low for k in CHART_KEYWORDS))
        ):
            return "CHART_OR_DIAGRAM"
        if image_count >= 1:
            return "IMAGE_HEAVY"
        if len(page_text.split()) <= 12:
            return "MINIMAL_TITLE"
        return "TEXT_ONLY"

    @staticmethod
    def _maybe_caption_with_vlm(png_bytes: bytes, page_text: str) -> Optional[tuple[str, str]]:
        """Optionally caption slide visuals via Gemini Vision or local Ollama VLM when configured."""
        gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
        ollama_vlm = os.getenv("STAGECOACH_OLLAMA_VLM", "").strip()
        if not gemini_key and not ollama_vlm or not png_bytes:
            return None

        b64_png = base64.b64encode(png_bytes).decode("ascii")
        prompt = (
            "Hãy mô tả ngắn gọn trong 1-2 câu tiếng Việt loại biểu đồ/sơ đồ, các khối/trục chính "
            "và xu hướng hoặc số liệu nổi bật trên slide này. "
            f"Text trên slide: {page_text[:300]}"
        )
        try:
            if gemini_key:
                url = (
                    "https://generativelanguage.googleapis.com/v1beta/models/"
                    f"gemini-2.0-flash:generateContent?key={gemini_key}"
                )
                payload = json.dumps(
                    {
                        "contents": [
                            {
                                "parts": [
                                    {"text": prompt},
                                    {"inline_data": {"mime_type": "image/png", "data": b64_png}},
                                ]
                            }
                        ]
                    }
                ).encode("utf-8")
                req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=6.0) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                caption = data["candidates"][0]["content"]["parts"][0]["text"].strip()
                if caption:
                    return caption, "gemini_vision"
            elif ollama_vlm:
                ollama_url = os.getenv("STAGECOACH_OLLAMA_URL", "http://127.0.0.1:11434/api/generate")
                payload = json.dumps({
                    "model": ollama_vlm,
                    "prompt": prompt,
                    "images": [b64_png],
                    "stream": False,
                    "keep_alive": "10m",
                    "options": {"temperature": 0.2, "num_predict": 160},
                }).encode("utf-8")
                req = urllib.request.Request(ollama_url, data=payload, headers={"Content-Type": "application/json"})
                opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                with opener.open(req, timeout=18.0) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                caption = str(data.get("response", "")).strip()
                if caption:
                    return caption, "ollama_vlm"
        except Exception:
            return None
        return None

    def analyze_slide(
        self,
        png_bytes: bytes,
        page_text: str,
        image_count: int = 0,
        drawing_count: int = 0,
        table_count: int = 0,
    ) -> SlideVisualAnalysis:
        whitespace_ratio = self._estimate_whitespace_ratio(png_bytes)
        struct = self._analyze_diagram_structure(png_bytes)
        visual_type = self._classify_visual_type(
            page_text,
            image_count,
            drawing_count,
            table_count,
            diagram_blocks=struct["diagram_blocks"],
            axis_lines=struct["axis_lines"],
        )

        vlm_res = self._maybe_caption_with_vlm(png_bytes, page_text)
        if vlm_res is not None:
            caption, backend = vlm_res
        else:
            backend = "local_layout_cv"
            caption = (
                f"Slide dạng {visual_type}: {image_count} hình ảnh, {table_count} bảng, "
                f"{drawing_count} nét vẽ, {struct['diagram_blocks']} khối sơ đồ/biểu đồ, "
                f"{struct['axis_lines']} đường trục/nối, khoảng trắng {int(whitespace_ratio * 100)}%."
            )

        return SlideVisualAnalysis(
            visual_type=visual_type,
            image_count=image_count,
            drawing_count=drawing_count,
            table_count=table_count,
            whitespace_ratio=whitespace_ratio,
            visual_caption=caption,
            vlm_backend=backend,
        )

    @classmethod
    def compute_clip_similarity(cls, png_bytes: bytes, spoken_text: str) -> Optional[float]:
        """Optional CLIP image-text similarity when STAGECOACH_ENABLE_CLIP=1."""
        if os.getenv("STAGECOACH_ENABLE_CLIP") != "1" or not png_bytes or not spoken_text.strip():
            return None
        if not cls._clip_attempted:
            cls._clip_attempted = True
            try:
                from PIL import Image
                from transformers import CLIPModel, CLIPProcessor

                cls._clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
                cls._clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
            except Exception:
                cls._clip_model = None
                cls._clip_processor = None
        if cls._clip_model is None or cls._clip_processor is None:
            return None
        try:
            from PIL import Image
            import torch

            image = Image.open(io.BytesIO(png_bytes)).convert("RGB")
            inputs = cls._clip_processor(
                text=[spoken_text[:200]], images=image, return_tensors="pt", padding=True, truncation=True
            )
            with torch.no_grad():
                outputs = cls._clip_model(**inputs)
                img_emb = outputs.image_embeds / outputs.image_embeds.norm(dim=-1, keepdim=True)
                txt_emb = outputs.text_embeds / outputs.text_embeds.norm(dim=-1, keepdim=True)
                sim = float((img_emb @ txt_emb.T).item())
            return float(np.clip((sim + 0.1) / 0.4, 0.0, 1.0))
        except Exception:
            return None
