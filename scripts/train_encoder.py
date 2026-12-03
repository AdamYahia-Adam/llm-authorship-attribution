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

from llm_attrib.data import cap_per_class  # noqa: E402
from llm_attrib.encoder import EncoderModel  # noqa: E402
from llm_attrib.runner import run_experiment  # noqa: E402


class SubsampledEncoder(EncoderModel):
    """Optionally cap the training set size (for quick timing runs)."""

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
    ap.add_argument("--max-train", type=int, default=None, help="cap training texts")
    ap.add_argument("--seeds", type=int, nargs="*", default=None, help="override seeds")
    ap.add_argument("--out-dir", default=None, help="override results folder (e.g. Google Drive)")
    ap.add_argument("--no-amp", action="store_true", help="train in full fp32 (slower)")
    ap.add_argument("--lr", type=float, default=None, help="override learning rate")
    ap.add_argument("--patience", type=int, default=None, help="epochs without improvement")
    ap.add_argument("--tag", default="", help="suffix for the results folder name")
    ap.add_argument("--val-only", action="store_true", help="diagnostic: skip the test sets")
    ap.add_argument("--save-model", action="store_true",
                    help="save trained weights (needed for the unseen-model and paraphrase tests)")
    ap.add_argument("--text-transform", choices=["newline_marker", "strip_newlines"],
                    default=None, help="how to treat line breaks in the input")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    if args.seeds:
        cfg["seeds"] = args.seeds
    if args.out_dir:
        cfg["out_dir"] = args.out_dir
    if args.no_amp:
        cfg["params"]["amp"] = False
    if args.lr is not None:
        cfg["params"]["lr"] = args.lr
    if args.text_transform:
        cfg["params"]["text_transform"] = args.text_transform
    if args.save_model:
        cfg["save_model"] = True
    if args.val_only:
        cfg["eval_splits"] = ["validation"]
    if args.patience is not None:
        cfg["params"]["patience"] = args.patience
    name = cfg["name"] + (f"_n{args.max_train}" if args.max_train else "") + args.tag
    if args.seeds and len(args.seeds) == 1:
        name += f"/seed{args.seeds[0]}"  # one folder per seed, so separate runs never overwrite
    run_experiment(
        cfg, lambda c, seed, classes: SubsampledEncoder(c["params"], seed, classes, args.max_train),
        name)


if __name__ == "__main__":
    main()
