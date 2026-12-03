"""Family 2: fine-tuned encoders (RoBERTa, DeBERTa-v3).

Plain PyTorch loop (no Trainer) so it behaves the same on CUDA, Apple
silicon (MPS) and CPU. Early stopping on validation macro-F1.
"""
from __future__ import annotations

import contextlib
import copy
import math
import random

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score


def pick_device():
    import torch
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int) -> None:
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def transform_text(text: str, mode: str | None) -> str:
    """Optional input transforms used to test how line breaks affect attribution.

    'newline_marker': replace each line break with a visible token, so tokenizers
                      that normalise whitespace (e.g. DeBERTa-v3's SentencePiece)
                      can still see paragraph structure.
    'strip_newlines': replace line breaks with spaces (removes the formatting cue).
    """
    if mode == "newline_marker":
        return text.replace("\n", " \u00b6 ")
    if mode == "strip_newlines":
        return " ".join(text.split())
    return text


class EncoderModel:
    def __init__(self, cfg: dict, seed: int, classes: list[str]):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        set_seed(seed)
        self.cfg, self.seed, self.classes = cfg, seed, classes
        self.label2id = {c: i for i, c in enumerate(classes)}
        self.device = pick_device()
        self.tok = AutoTokenizer.from_pretrained(cfg["model_name"])
        self.model = AutoModelForSequenceClassification.from_pretrained(
            cfg["model_name"], num_labels=len(classes),
            id2label=dict(enumerate(classes)), label2id=self.label2id,
            # Always train in fp32 master weights. Some checkpoints (e.g. DeBERTa-v3)
            # are stored in fp16 and newer transformers would load them as fp16,
            # which breaks mixed-precision training ("Attempting to unscale FP16 gradients").
            torch_dtype=torch.float32,
        ).to(self.device)
        self.torch = torch
        # Mixed precision on NVIDIA GPUs (e.g. Colab T4): ~2-3x faster, less memory.
        self.use_amp = bool(cfg.get("amp", True)) and self.device.type == "cuda"
        print(f"  device: {self.device}" + (" (fp16 mixed precision)" if self.use_amp else ""),
              flush=True)

    def _free_memory(self) -> None:
        """Release cached GPU memory between phases. Apple MPS in particular can
        run out of memory after a few epochs without this."""
        import gc
        gc.collect()
        if self.device.type == "mps":
            self.torch.mps.empty_cache()
        elif self.device.type == "cuda":
            self.torch.cuda.empty_cache()

    def _autocast(self):
        if not self.use_amp:
            return contextlib.nullcontext()
        return self.torch.autocast(device_type="cuda", dtype=self.torch.float16)

    def _batches(self, texts: list[str], labels: list[int] | None, bs: int, shuffle: bool):
        idx = list(range(len(texts)))
        if shuffle:
            random.Random(self.seed).shuffle(idx)
        for i in range(0, len(idx), bs):
            chunk = idx[i:i + bs]
            mode = self.cfg.get("text_transform")
            enc = self.tok([transform_text(texts[j], mode) for j in chunk], truncation=True,
                           padding=True,
                           max_length=self.cfg.get("max_length", 512), return_tensors="pt")
            enc = {k: v.to(self.device) for k, v in enc.items()}
            y = None if labels is None else self.torch.tensor(
                [labels[j] for j in chunk], device=self.device)
            yield enc, y

    def fit(self, train: pd.DataFrame, val: pd.DataFrame) -> None:
        from transformers import get_linear_schedule_with_warmup

        torch, cfg = self.torch, self.cfg
        texts = train["text"].tolist()
        labels = [self.label2id[y] for y in train["label"]]
        self.n_trained = len(texts)
        bs, accum = cfg.get("batch_size", 16), cfg.get("grad_accum", 1)
        epochs = cfg.get("epochs", 5)
        steps = math.ceil(len(texts) / bs / accum) * epochs
        opt = torch.optim.AdamW(self.model.parameters(), lr=cfg.get("lr", 2e-5),
                                weight_decay=cfg.get("weight_decay", 0.01))
        sched = get_linear_schedule_with_warmup(opt, int(cfg.get("warmup", 0.06) * steps), steps)
        scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

        best_f1, best_state, patience = -1.0, None, 0
        self.history = []
        for epoch in range(epochs):
            self.model.train()
            for step, (enc, y) in enumerate(self._batches(texts, labels, bs, shuffle=True)):
                with self._autocast():
                    loss = self.model(**enc, labels=y).loss / accum
                scaler.scale(loss).backward()
                if (step + 1) % accum == 0:
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    scaler.step(opt)
                    scaler.update()
                    sched.step()
                    opt.zero_grad()
                if step % 200 == 0:
                    print(f"  epoch {epoch + 1} step {step} loss {loss.item() * accum:.4f}",
                          flush=True)
            self._free_memory()
            pred, _ = self.predict(val["text"])
            self._free_memory()
            f1 = f1_score(val["label"], pred, average="macro", zero_division=0)
            print(f"  epoch {epoch + 1}: validation macro-F1 {f1:.4f}", flush=True)
            self.history.append({"epoch": epoch + 1, "val_macro_f1": round(float(f1), 4)})
            if f1 > best_f1:
                best_f1, patience = f1, 0
                best_state = copy.deepcopy({k: v.detach().cpu() for k, v in
                                            self.model.state_dict().items()})
            else:
                patience += 1
                if patience >= cfg.get("patience", 1):
                    print("  early stopping", flush=True)
                    break
        if best_state is not None:
            self.model.load_state_dict(best_state)

    def save(self, path) -> None:
        """Save weights, tokenizer and the settings needed to reload for evaluation."""
        import json
        from pathlib import Path
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(path)
        self.tok.save_pretrained(path)
        meta = {"kind": "encoder", "classes": self.classes,
                "params": {k: v for k, v in self.cfg.items() if k != "model_name"},
                "base_model": self.cfg["model_name"]}
        (path / "attrib_meta.json").write_text(json.dumps(meta, indent=2))

    def predict(self, texts) -> tuple[list[str], np.ndarray]:
        torch = self.torch
        self.model.eval()
        probs = []
        with torch.no_grad():
            for enc, _ in self._batches(list(texts), None, self.cfg.get("eval_batch_size", 64),
                                        shuffle=False):
                with self._autocast():
                    logits = self.model(**enc).logits
                probs.append(torch.softmax(logits.float(), -1).cpu().numpy())
        proba = np.concatenate(probs) if probs else np.zeros((0, len(self.classes)))
        return [self.classes[i] for i in proba.argmax(1)], proba
