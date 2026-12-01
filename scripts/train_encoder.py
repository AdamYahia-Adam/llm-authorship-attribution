"""Fine-tune and evaluate an encoder (RoBERTa / DeBERTa-v3).

Usage:
    python scripts/train_encoder.py --config configs/encoder_roberta.yaml
    python scripts/train_encoder.py --config configs/encoder_deberta.yaml

Tip: try a quick run first with --max-train 2000 --seeds 13 to check timing.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from llm_attrib.encoder import EncoderModel  # noqa: E402
from llm_attrib.runner import run_experiment  # noqa: E402


class SubsampledEncoder(EncoderModel):
    """Optionally cap the training set size (for quick timing runs)."""

    def __init__(self, cfg, seed, classes, max_train=None):
        super().__init__(cfg, seed, classes)
        self.max_train = max_train

    def fit(self, train, val):
        if self.max_train and len(train) > self.max_train:
            train = train.groupby("label", group_keys=False).apply(
                lambda g: g.sample(min(len(g), self.max_train // train["label"].nunique()),
                                   random_state=self.seed))
            val = val.sample(min(len(val), max(500, self.max_train // 5)), random_state=self.seed)
        super().fit(train, val)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--max-train", type=int, default=None, help="cap training texts")
    ap.add_argument("--seeds", type=int, nargs="*", default=None, help="override seeds")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    if args.seeds:
        cfg["seeds"] = args.seeds
    name = cfg["name"] + (f"_n{args.max_train}" if args.max_train else "")
    run_experiment(
        cfg, lambda c, seed, classes: SubsampledEncoder(c["params"], seed, classes, args.max_train),
        name)


if __name__ == "__main__":
    main()
