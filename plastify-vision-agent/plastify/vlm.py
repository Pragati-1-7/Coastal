"""Local Qwen VLM (via Ollama) for scene understanding.

The VLM gets the frame plus the YOLO summary as a hint and must answer with a
strict JSON schema. Its output is validated with pydantic; if it times out or
returns junk, the graph falls back to YOLO-only rules.
"""
from __future__ import annotations

import json
from typing import Literal

import cv2
import numpy as np
from pydantic import BaseModel, Field, ValidationError

Status = Literal["EMPTY", "LOW", "MODERATE", "HIGH", "OVERFLOWING", "UNCLEAR"]
WaterCondition = Literal["clear", "murky", "black_sewage", "oily_sheen", "foamy", "discoloured", "not_visible"]
Hazard = Literal["sharp_or_medical", "dead_animal", "oil_or_chemical", "foam", "sewage", "fire_or_smoke",
                 "construction_debris", "batteries_or_e_waste", "water_hyacinth"]


class VLMAssessment(BaseModel):
    status: Status
    waterway_visible: bool = Field(description="A drain, nallah, canal, river or creek with water is visible")
    fill_percent: int = Field(ge=0, le=100, description="Percent of the visible water surface covered by floating waste")
    boom_visible: bool = Field(description="A floating trash boom / barrier is visible (often it is not)")
    water_flow_blocked: bool
    water_condition: WaterCondition = Field("not_visible", description="Colour/state of the water itself")
    dumping_on_bank: bool = Field(False, description="Garbage piles dumped on the bank or road next to the water")
    dominant_waste: list[str] = Field(default_factory=list, max_length=6)
    hazards: list[Hazard] = Field(default_factory=list, max_length=6, description="Only hazards clearly visible")
    confidence: float = Field(ge=0, le=1)
    description: str = Field(max_length=400)


SYSTEM = (
    "You are an inspection assistant for cameras watching urban drains (nallahs), canals and rivers "
    "in Mumbai, usually where a floating trash boom is installed. You look at one camera frame and judge "
    "how much waste is floating on or clogging the water channel. A boom may or may not be in view; "
    "judge the waste on the water either way. Be factual and only describe what is visible. "
    "Never invent people, places or numbers."
)

PROMPT = """Assess the floating waste in this camera frame.

Object detector hint (may be wrong): {hint}

Status scale (judge the water channel and its banks):
- EMPTY: water surface basically clean
- LOW: a few scattered items (a bottle or two)
- MODERATE: clearly visible litter in or along the water, channel still flowing
- HIGH: thick mats or large patches of waste on the water, needs cleaning soon
- OVERFLOWING: waste covers most of the channel, piles up, or blocks the water flow
- UNCLEAR: no drain/canal/river water is visible, or the image is too dark/blurred to judge

Rules:
- Waste inside a boat, cart, sack or held by a person is being collected; it is NOT floating waste.
- Ignore people, vehicles and buildings; judge only the water channel.
- Set waterway_visible=false only if no drain, canal, river or creek water is in the frame.
- fill_percent: your estimate of how much of the visible water surface is covered by waste, 0-100.
  It must match the status: EMPTY 0-5, LOW 5-15, MODERATE 15-40, HIGH 40-75, OVERFLOWING 75-100.
- water_condition: the water itself (black_sewage = black/grey sewage water; oily_sheen = rainbow film;
  foamy = white chemical foam; discoloured = unusual colours like red, blue or bright green).
- hazards: almost always an EMPTY list []. Add an item only if you can point to that exact object in the image:
  syringes/needles/blister packs -> sharp_or_medical; an animal body -> dead_animal; visible smoke or flames ->
  fire_or_smoke; green floating plants -> water_hyacinth. Ordinary plastic, bags, dirt or dark water are NOT hazards.
- dumping_on_bank: true if garbage is piled on the bank, slope or road next to the water.

Reply ONLY with JSON matching the schema."""

# Qwen3-VL ignores think=False and writes ~2000 hidden reasoning tokens before answering
# (5 min per frame on CPU). Pre-filling an empty think block makes it answer directly (~10 s).
NO_THINK = {"role": "assistant", "content": "<think>\n\n</think>\n\n"}


def _encode(frame: np.ndarray, max_side: int) -> bytes:
    h, w = frame.shape[:2]
    s = min(1.0, max_side / max(h, w))
    if s < 1:
        frame = cv2.resize(frame, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise ValueError("JPEG encode failed")
    return buf.tobytes()


class QwenVLM:
    def __init__(self, host: str, model: str, timeout: float = 300, max_side: int = 1024):
        import ollama

        self.client = ollama.Client(host=host, timeout=timeout)
        self.model = model
        self.max_side = max_side

    def _chat(self, **kw):
        try:
            return self.client.chat(think=False, **kw)
        except TypeError:  # older ollama client without `think`
            return self.client.chat(**kw)

    def assess(self, frame: np.ndarray, yolo_hint: dict) -> VLMAssessment:
        hint = json.dumps({k: yolo_hint[k] for k in ("count", "by_class", "coverage")})
        resp = self._chat(
            model=self.model,
            messages=[
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": PROMPT.format(hint=hint), "images": [_encode(frame, self.max_side)]},
                NO_THINK,
            ],
            format=VLMAssessment.model_json_schema(),
            options={"temperature": 0.1, "num_ctx": 4096},
            keep_alive="2m",  # unload soon after: we only run 1-2x per hour
        )
        content = resp["message"]["content"]
        try:
            return VLMAssessment.model_validate_json(content)
        except ValidationError:
            # one repair attempt: strip fences / trailing text
            start, end = content.find("{"), content.rfind("}")
            return VLMAssessment.model_validate_json(content[start:end + 1])

    def write_report(self, facts: dict, language: str = "English") -> str:
        """Short human-readable incident text, generated from verified facts only."""
        system = ("You write short, factual municipal field reports. "
                  "Use ONLY the facts given. Do not add numbers, names or places that are not in the facts.")
        user = (f"Write a 3-5 sentence incident report in {language} for the ward cleaning team. "
                f"End with a clear action request.\nFacts:\n{json.dumps(facts, indent=1, ensure_ascii=False)}")
        # qwen3-vl:4b is a thinking model that ignores think=False; an empty pre-filled
        # <think></think> block in raw mode makes it answer directly.
        prompt = (f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n"
                  "<|im_start|>assistant\n<think>\n\n</think>\n\n")
        resp = self.client.generate(model=self.model, prompt=prompt, raw=True, keep_alive="2m",
                                    options={"temperature": 0.2, "num_ctx": 4096, "num_predict": 300,
                                             "stop": ["<|im_end|>", "<|im_start|>"]})
        text = resp["response"].strip()
        return text.split("</think>")[-1].strip()
