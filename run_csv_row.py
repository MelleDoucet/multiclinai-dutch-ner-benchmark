#!/usr/bin/env python3
"""Run one training job from a CSV run grid row."""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from pathlib import Path


DEFAULT_DATA_ROOT = (
    "MultiClinAI-training+NER_test_bg_v1.2.1_260320/"
    "MultiClinNER/MultiClinNER-nl/MultiClinNER-nl-train"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run one train_medroberta_dutch_ner.py job from a CSV row.")
    parser.add_argument("--csv", type=Path, required=True, help="Run grid CSV.")
    parser.add_argument("--row", type=int, required=True, help="1-based data row index, excluding the header.")
    parser.add_argument("--data-root", default=DEFAULT_DATA_ROOT)
    parser.add_argument(
        "--save-predictions",
        action="store_true",
        help="Forward --save-predictions to the training script.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with args.csv.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    if args.row < 1 or args.row > len(rows):
        raise SystemExit(f"Row {args.row} is outside the CSV range 1..{len(rows)}")

    row = rows[args.row - 1]
    if row["learning_rate"] == "SELECT_FROM_TUNING":
        raise SystemExit("This row still has learning_rate=SELECT_FROM_TUNING.")

    command = [
        sys.executable,
        "train_medroberta_dutch_ner.py",
        "--data-root",
        args.data_root,
        "--entity-types",
        row["entity_types"],
        "--model-name",
        row["model_name"],
        "--output-dir",
        row["output_dir"],
        "--validation-ratio",
        row["validation_ratio"],
        "--test-ratio",
        row["test_ratio"],
        "--train-fraction",
        row["train_fraction"],
        "--seed",
        row["seed"],
        "--num-train-epochs",
        row["num_train_epochs"],
        "--train-batch-size",
        row["train_batch_size"],
        "--eval-batch-size",
        row["eval_batch_size"],
        "--learning-rate",
        row["learning_rate"],
        "--weight-decay",
        row["weight_decay"],
        "--warmup-ratio",
        row["warmup_ratio"],
        "--max-length",
        row["max_length"],
        "--chunking",
        row["chunking"],
        "--metrics-csv",
        row["metrics_csv"],
    ]
    if row.get("gradient_accumulation_steps"):
        command.extend(["--gradient-accumulation-steps", row["gradient_accumulation_steps"]])
    if row.get("no_add_prefix_space", "").lower() in {"1", "true", "yes"}:
        command.append("--no-add-prefix-space")
    if row.get("bf16", "").lower() in {"1", "true", "yes"}:
        command.append("--bf16")
    if row.get("fp16", "").lower() in {"1", "true", "yes"}:
        command.append("--fp16")
    if args.save_predictions:
        command.append("--save-predictions")

    print("Running CSV row", args.row)
    print(" ".join(command), flush=True)
    subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
