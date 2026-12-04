"""Optional DistilBERT classifier (install with: uv sync --extra bert).

The model reads the instruction and the readback as a sentence pair and
predicts one of the three labels. Training uses the train split; the epoch with
the best validation mismatch F1 is kept. On an Apple-silicon laptop (MPS) or a
GPU, 2 epochs over 3,000 pairs take a few minutes; on CPU expect longer.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

from .metrics import mismatch_scores
from .normalize import normalize
from .phraseology import LABELS

BASE_MODEL = "distilbert-base-uncased"
MAX_LEN = 96


def _imports():
    try:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except ImportError as exc:  # pragma: no cover - depends on optional extra
        raise RuntimeError("DistilBERT needs the optional extra: uv sync --extra bert") from exc
    return torch, AutoTokenizer, AutoModelForSequenceClassification


def _device(torch):
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def available(model_dir: Path) -> bool:
    try:
        _imports()
    except RuntimeError:
        return False
    return (Path(model_dir) / "config.json").exists()


class DistilBertClassifier:
    name = "distilbert"

    def __init__(self, model_dir: Path):
        torch, AutoTokenizer, AutoModel = _imports()
        self.torch = torch
        self.device = _device(torch)
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModel.from_pretrained(model_dir).to(self.device).eval()
        meta = Path(model_dir) / "clearguard_meta.json"
        self.version = json.loads(meta.read_text())["version"] if meta.exists() else "distilbert"

    def predict_proba(self, pairs: list[tuple[str, str]], batch_size: int = 64) -> list[dict[str, float]]:
        out = []
        with self.torch.no_grad():
            for i in range(0, len(pairs), batch_size):
                chunk = pairs[i : i + batch_size]
                enc = self.tokenizer(
                    [normalize(a) for a, _ in chunk],
                    [normalize(b) for _, b in chunk],
                    truncation=True,
                    max_length=MAX_LEN,
                    padding=True,
                    return_tensors="pt",
                ).to(self.device)
                probs = self.torch.softmax(self.model(**enc).logits, dim=-1).cpu().tolist()
                out += [{LABELS[j]: p[j] for j in range(len(LABELS))} for p in probs]
        return out

    def predict(self, pairs: list[tuple[str, str]]) -> list[str]:
        return [max(p, key=p.get) for p in self.predict_proba(pairs)]


def train(train_rows: list[dict], val_rows: list[dict], out_dir: Path, epochs: int = 2,
          batch_size: int = 32, lr: float = 5e-5, seed: int = 7102) -> dict:
    torch, AutoTokenizer, AutoModel = _imports()
    torch.manual_seed(seed)
    device = _device(torch)
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModel.from_pretrained(
        BASE_MODEL, num_labels=len(LABELS),
        id2label=dict(enumerate(LABELS)), label2id={l: i for i, l in enumerate(LABELS)},
    ).to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=lr)

    def encode(rows):
        return tokenizer(
            [normalize(r["instruction"]) for r in rows],
            [normalize(r["readback"]) for r in rows],
            truncation=True, max_length=MAX_LEN, padding=True, return_tensors="pt",
        )

    labels = torch.tensor([LABELS.index(r["label"]) for r in train_rows])
    enc = encode(train_rows)
    out_dir = Path(out_dir)
    history, best_f1 = [], -1.0
    start = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(train_rows))
        for i in range(0, len(order), batch_size):
            idx = order[i : i + batch_size]
            batch = {k: v[idx].to(device) for k, v in enc.items()}
            loss = model(**batch, labels=labels[idx].to(device)).loss
            loss.backward()
            optim.step()
            optim.zero_grad()
        model.eval()
        preds = []
        with torch.no_grad():
            for i in range(0, len(val_rows), 64):
                v = {k: t.to(device) for k, t in encode(val_rows[i : i + 64]).items()}
                preds += [LABELS[j] for j in model(**v).logits.argmax(-1).cpu().tolist()]
        s = mismatch_scores([r["label"] for r in val_rows], preds)
        f1 = 0.0 if s["recall"] + s["precision"] == 0 else 2 * s["recall"] * s["precision"] / (s["recall"] + s["precision"])
        history.append({"epoch": epoch, **s, "f1": f1, "seconds": round(time.time() - start, 1)})
        print(f"epoch {epoch}: val recall {s['recall']:.3f} precision {s['precision']:.3f}")
        if f1 > best_f1:
            best_f1 = f1
            model.save_pretrained(out_dir)
            tokenizer.save_pretrained(out_dir)
    # The version names the actual weights: the same seed gives different weights on CPU, MPS and CUDA.
    weights = next((out_dir / n for n in ("model.safetensors", "pytorch_model.bin") if (out_dir / n).exists()), None)
    digest = hashlib.sha256(weights.read_bytes()).hexdigest()[:8] if weights else "unsaved"
    meta = {"version": f"distilbert-e{epochs}-lr{lr:g}-seed{seed}-{digest}", "base_model": BASE_MODEL,
            "device": str(device), "seed": seed, "history": history}
    (out_dir / "clearguard_meta.json").write_text(json.dumps(meta, indent=2))
    return meta
