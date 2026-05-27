#!/usr/bin/env python3
"""Run BioClinical ModernBERT with its full 8192-token context and no chunking."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


DEFAULT_DATA_ROOT = (
    "MultiClinAI-training+NER_test_bg_v1.2.1_260320/"
    "MultiClinNER/MultiClinNER-nl/MultiClinNER-nl-train"
)
MODEL_NAME = "thomas-sounack/BioClinical-ModernBERT-base"


def parse_args() -> argparse.Namespace:
    """Read the small set of settings that should vary across full-context runs."""

    parser = argparse.ArgumentParser(
        description="Fine-tune BioClinical ModernBERT on full notes using max_length=8192 and chunking=none."
    )
    parser.add_argument("--data-root", default=DEFAULT_DATA_ROOT)
    parser.add_argument(
        "--entity-types",
        nargs="+",
        choices=["disease", "symptom", "procedure", "treatment"],
        required=True,
    )
    parser.add_argument("--seed", type=int, default=14)
    parser.add_argument("--train-fraction", type=float, default=1.0)
    parser.add_argument("--validation-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--learning-rate", type=float, default=3e-5)
    parser.add_argument("--num-train-epochs", type=float, default=12.0)
    parser.add_argument("--train-batch-size", type=int, default=1)
    parser.add_argument("--eval-batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=16)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--metrics-csv", type=Path, default=Path("outputs/metrics_bioclinical_full_context.csv"))
    parser.add_argument("--bf16", action="store_true", help="Forward --bf16 to the training script.")
    parser.add_argument("--fp16", action="store_true", help="Forward --fp16 to the training script.")
    parser.add_argument("--save-predictions", action="store_true")
    parser.add_argument(
        "--no-add-prefix-space",
        action="store_true",
        help="Forward --no-add-prefix-space if this tokenizer rejects add_prefix_space.",
    )
    return parser.parse_args()


def default_output_dir(entity_types: list[str], seed: int) -> Path:
    """Build the same output folder shape used by the other final runs."""

    entity_key = "+".join("procedure" if entity_type == "treatment" else entity_type for entity_type in entity_types)
    return Path("outputs/final/bioclinical_modernbert_full_context") / entity_key / f"seed_{seed}"


def main() -> None:
    """Forward a full-context BioClinical ModernBERT run to the main trainer."""

    args = parse_args()
    output_dir = args.output_dir if args.output_dir is not None else default_output_dir(args.entity_types, args.seed)

    command = [
        sys.executable,
        "train_medroberta_dutch_ner.py",
        "--data-root",
        args.data_root,
        "--entity-types",
        *args.entity_types,
        "--model-name",
        MODEL_NAME,
        "--output-dir",
        str(output_dir),
        "--validation-ratio",
        str(args.validation_ratio),
        "--test-ratio",
        str(args.test_ratio),
        "--train-fraction",
        str(args.train_fraction),
        "--seed",
        str(args.seed),
        "--num-train-epochs",
        str(args.num_train_epochs),
        "--train-batch-size",
        str(args.train_batch_size),
        "--eval-batch-size",
        str(args.eval_batch_size),
        "--gradient-accumulation-steps",
        str(args.gradient_accumulation_steps),
        "--learning-rate",
        str(args.learning_rate),
        "--weight-decay",
        str(args.weight_decay),
        "--warmup-ratio",
        str(args.warmup_ratio),
        "--max-length",
        "8192",
        "--chunking",
        "none",
        "--metrics-csv",
        str(args.metrics_csv),
    ]

    if args.bf16:
        command.append("--bf16")
    if args.fp16:
        command.append("--fp16")
    if args.save_predictions:
        command.append("--save-predictions")
    if args.no_add_prefix_space:
        command.append("--no-add-prefix-space")

    print("Running BioClinical ModernBERT full-context job")
    print(" ".join(command), flush=True)
    subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
