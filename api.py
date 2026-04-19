from __future__ import annotations

import json
import os
import time
from pathlib import Path

import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from transformers import BertForSequenceClassification, BertTokenizer

DEFAULT_CLASSES = [
    "正常", "赌博博彩", "招嫖色情", "办假证", "虚假办卡",
    "违禁药品", "违规提现", "虚假证明", "虚假手机卡", "地下黑贷", "新类型",
]

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = Path(os.getenv("MODEL_DIR", BASE_DIR / "saved_model"))
MAX_LEN = int(os.getenv("MAX_LEN", "128"))

app = FastAPI(title="Spam Detector API", version="1.0.0")


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=2000, description="待分类文本")
    top_k: int = Field(3, ge=1, le=11, description="返回前 k 个候选类别")


class TopResult(BaseModel):
    label_id: int
    label: str
    score: float


class PredictResponse(BaseModel):
    label_id: int
    label: str
    confidence: float
    elapsed_ms: float
    top_k: list[TopResult]


def load_class_names(model_dir: Path, num_labels: int) -> list[str]:
    classes_json = model_dir / "classes.json"
    if classes_json.exists():
        with classes_json.open(encoding="utf-8") as f:
            names = json.load(f)
        if isinstance(names, list) and names:
            return names

    class_txt = BASE_DIR / "dataset" / "class.txt"
    if class_txt.exists():
        names_map: dict[int, str] = {}
        with class_txt.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split(None, 1)
                if len(parts) == 2 and parts[0].isdigit():
                    names_map[int(parts[0])] = parts[1]
        if names_map:
            return [names_map.get(i, str(i)) for i in range(num_labels)]

    return DEFAULT_CLASSES[:num_labels]


@app.on_event("startup")
def startup_event() -> None:
    if not MODEL_DIR.exists():
        raise RuntimeError(f"模型目录不存在: {MODEL_DIR}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = BertTokenizer.from_pretrained(str(MODEL_DIR))
    model = BertForSequenceClassification.from_pretrained(str(MODEL_DIR))
    model.to(device)
    model.eval()

    class_names = load_class_names(MODEL_DIR, model.config.num_labels)

    app.state.device = device
    app.state.tokenizer = tokenizer
    app.state.model = model
    app.state.class_names = class_names


@app.get("/")
def demo_page() -> FileResponse:
    return FileResponse(BASE_DIR / "static" / "demo.html")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest) -> PredictResponse:
    start = time.perf_counter()
    text = payload.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="text 不能为空")

    tokenizer = app.state.tokenizer
    model = app.state.model
    device = app.state.device
    class_names = app.state.class_names

    encoded = tokenizer(
        text,
        truncation=True,
        padding="max_length",
        max_length=MAX_LEN,
        return_tensors="pt",
    )
    encoded = {k: v.to(device) for k, v in encoded.items()}

    with torch.no_grad():
        logits = model(**encoded).logits
        probs = torch.softmax(logits, dim=1)[0].cpu().tolist()

    best_label_id = int(max(range(len(probs)), key=probs.__getitem__))
    best_label = class_names[best_label_id] if best_label_id < len(class_names) else str(best_label_id)

    ranked = sorted(range(len(probs)), key=probs.__getitem__, reverse=True)[: payload.top_k]
    top_k = [
        TopResult(
            label_id=i,
            label=class_names[i] if i < len(class_names) else str(i),
            score=round(float(probs[i]), 6),
        )
        for i in ranked
    ]

    return PredictResponse(
        label_id=best_label_id,
        label=best_label,
        confidence=round(float(probs[best_label_id]), 6),
        elapsed_ms=round((time.perf_counter() - start) * 1000, 3),
        top_k=top_k,
    )
