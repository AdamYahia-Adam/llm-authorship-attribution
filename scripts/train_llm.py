"""Fine-tune and evaluate Mistral-7B with QLoRA (needs an NVIDIA GPU, ~15 GB).

Usage (Kaggle/Colab, Hugging Face token in HF_TOKEN for the gated Mistral weights):
    python scripts/train_llm.py --config configs/llm_mistral.yaml --seeds 13 --max-train 6000 --save-model
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from llm_attrib.data import cap_per_class  # noqa: E402
from llm_attrib.llm_lora import LoraLLMModel  # noqa: E402
from llm_attrib.runner import run_experiment  # noqa: E402


class SubsampledLLM(LoraLLMModel):
    def __init__(self, cfg, seed, classes, max_train=None):
        super().__init__(cfg, seed, classes)
        self.max_train = max_train

    def fit(self, train, val):
        if self.max_train and len(train) > self.max_train:
            train = cap_per_class(train, self.max_train, self.seed)
            val = val.sample(min(len(val), max(500, self.max_train // 5)), random_state=self.seed)
        super().fit(train, val)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--max-train", type=int, default=6000)
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--save-model", action="store_true")
    ap.add_argument("--val-only", action="store_true")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    if args.seeds:
        cfg["seeds"] = args.seeds
    if args.out_dir:
        cfg["out_dir"] = args.out_dir
    if args.save_model:
        cfg["save_model"] = True
    if args.val_only:
        cfg["eval_splits"] = ["validation"]
    name = cfg["name"] + (f"_n{args.max_train}" if args.max_train else "")
    if args.seeds and len(args.seeds) == 1:
        name += f"/seed{args.seeds[0]}"
    run_experiment(cfg, lambda c, seed, classes: SubsampledLLM(c["params"], seed, classes,
                                                               args.max_train), name)


if __name__ == "__main__":
    main()
