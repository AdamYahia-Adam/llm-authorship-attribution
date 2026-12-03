"""Train and evaluate a stylometric or surface-feature baseline.

Usage:
    python scripts/run_baseline.py --config configs/baseline_tfidf.yaml
    python scripts/run_baseline.py --config configs/baseline_surface.yaml
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from llm_attrib.baseline import SklearnModel  # noqa: E402
from llm_attrib.runner import run_experiment  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--save-model", action="store_true", help="save the trained pipeline")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    if args.save_model:
        cfg["save_model"] = True
    name = cfg["model"]
    run_experiment(cfg, lambda c, seed, classes: SklearnModel(name, c.get("params", {}), seed,
                                                             classes), name)


if __name__ == "__main__":
    main()
