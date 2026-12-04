"""Family 3: a 7B decoder LLM (Mistral-7B) fine-tuned with QLoRA for attribution.

The LLM gets a classification head over its last token (MistralForSequenceClassification),
the base weights are loaded in 4-bit NF4 and frozen, and only small LoRA adapters plus the
head are trained. Runs on one NVIDIA GPU with ~15 GB (e.g. a Kaggle/Colab T4).
Same interface as the other model families: fit(train, val), predict(texts), save(path).
"""
from __future__ import annotations

import copy
import json
import math
import random
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score


class LoraLLMModel:
    def __init__(self, cfg: dict, seed: int, classes: list[str], adapter_path: str | None = None):
        import torch
        from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
        from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                                  BitsAndBytesConfig)

        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        self.torch, self.cfg, self.seed, self.classes = torch, cfg, seed, classes
        self.label2id = {c: i for i, c in enumerate(classes)}
        self.device = torch.device("cuda")
        base = cfg["model_name"]

        self.tok = AutoTokenizer.from_pretrained(base)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.tok.padding_side = "right"  # the head reads the last non-pad token

        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                   bnb_4bit_compute_dtype=torch.float16,
                                   bnb_4bit_use_double_quant=True)
        model = AutoModelForSequenceClassification.from_pretrained(
            base, num_labels=len(classes), id2label=dict(enumerate(classes)),
            label2id=self.label2id, quantization_config=quant, device_map={"": 0},
            torch_dtype=torch.float16)
        model.config.pad_token_id = self.tok.pad_token_id
        model.config.use_cache = False

        if adapter_path:  # reload a trained adapter for evaluation
            self.model = PeftModel.from_pretrained(model, adapter_path)
        else:
            model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
            lora = LoraConfig(task_type="SEQ_CLS", r=cfg.get("lora_r", 16),
                              lora_alpha=cfg.get("lora_alpha", 32),
                              lora_dropout=cfg.get("lora_dropout", 0.05),
                              target_modules=cfg.get("target_modules",
                                                     ["q_proj", "k_proj", "v_proj", "o_proj"]))
            self.model = get_peft_model(model, lora)
            # the classification head is new, so it is trained in full precision
            for name, p in self.model.named_parameters():
                if "score" in name:
                    p.data = p.data.float()
                    p.requires_grad = True
            self.model.print_trainable_parameters()
        print(f"  device: cuda (4-bit base, fp16 compute) | model: {base}", flush=True)

    def _batches(self, texts, labels, bs, shuffle):
        idx = list(range(len(texts)))
        if shuffle:
            random.Random(self.seed).shuffle(idx)
        for i in range(0, len(idx), bs):
            chunk = idx[i:i + bs]
            enc = self.tok([texts[j] for j in chunk], truncation=True, padding=True,
                           max_length=self.cfg.get("max_length", 512), return_tensors="pt")
            enc = {k: v.to(self.device) for k, v in enc.items()}
            y = None if labels is None else self.torch.tensor([labels[j] for j in chunk],
                                                               device=self.device)
            yield enc, y

    def _free(self):
        import gc
        gc.collect()
        self.torch.cuda.empty_cache()

    def fit(self, train: pd.DataFrame, val: pd.DataFrame) -> None:
        from transformers import get_linear_schedule_with_warmup
        torch, cfg = self.torch, self.cfg
        texts = train["text"].tolist()
        labels = [self.label2id[y] for y in train["label"]]
        self.n_trained = len(texts)
        bs, accum, epochs = cfg.get("batch_size", 4), cfg.get("grad_accum", 4), cfg.get("epochs", 2)
        steps = math.ceil(len(texts) / bs / accum) * epochs
        params = [p for p in self.model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=cfg.get("lr", 1e-4), weight_decay=cfg.get("weight_decay", 0.0))
        sched = get_linear_schedule_with_warmup(opt, int(cfg.get("warmup", 0.05) * steps), steps)
        scaler = torch.amp.GradScaler("cuda")

        best_f1, best_state, patience, self.history = -1.0, None, 0, []
        for epoch in range(epochs):
            self.model.train()
            for step, (enc, y) in enumerate(self._batches(texts, labels, bs, shuffle=True)):
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    loss = self.model(**enc, labels=y).loss / accum
                scaler.scale(loss).backward()
                if (step + 1) % accum == 0:
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    scaler.step(opt)
                    scaler.update()
                    sched.step()
                    opt.zero_grad()
                if step % 100 == 0:
                    print(f"  epoch {epoch + 1} step {step} loss {loss.item() * accum:.4f}", flush=True)
            self._free()
            pred, _ = self.predict(val["text"])
            self._free()
            f1 = f1_score(val["label"], pred, average="macro", zero_division=0)
            print(f"  epoch {epoch + 1}: validation macro-F1 {f1:.4f}", flush=True)
            self.history.append({"epoch": epoch + 1, "val_macro_f1": round(float(f1), 4)})
            if f1 > best_f1:
                best_f1, patience = f1, 0
                best_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()
                              if "lora" in k or "score" in k}
            else:
                patience += 1
                if patience >= cfg.get("patience", 1):
                    print("  early stopping", flush=True)
                    break
        if best_state is not None:
            self.model.load_state_dict(best_state, strict=False)

    def predict(self, texts) -> tuple[list[str], np.ndarray]:
        torch = self.torch
        self.model.eval()
        probs = []
        with torch.no_grad():
            for enc, _ in self._batches(list(texts), None, self.cfg.get("eval_batch_size", 16),
                                        shuffle=False):
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    logits = self.model(**enc).logits
                probs.append(torch.softmax(logits.float(), -1).cpu().numpy())
        proba = np.concatenate(probs) if probs else np.zeros((0, len(self.classes)))
        return [self.classes[i] for i in proba.argmax(1)], proba

    def save(self, path) -> None:
        """Save only the LoRA adapter and head (~30-60 MB), not the 7B base model."""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(path)
        self.tok.save_pretrained(path)
        meta = {"kind": "lora", "classes": self.classes,
                "params": copy.deepcopy(self.cfg), "base_model": self.cfg["model_name"]}
        (path / "attrib_meta.json").write_text(json.dumps(meta, indent=2))
