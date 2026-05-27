#!/usr/bin/env python3
"""Plot data-efficiency F1 scores from benchmark CSV outputs."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt


MODELS = [
    ("CLTL/MedRoBERTa.nl", "MedRoBERTa.nl"),
    ("pdelobelle/robbert-v2-dutch-base", "RobBERT v2"),
    ("FacebookAI/xlm-roberta-base", "XLM-RoBERTa"),
    ("thomas-sounack/BioClinical-ModernBERT-base", "BioClinical ModernBERT"),
]

ENTITIES = [
    ("disease", "DISEASE"),
    ("symptom", "SYMPTOM"),
    ("procedure", "PROCEDURE"),
]

FRACTIONS = [0.10, 0.25, 0.50, 0.75, 1.00]
FRACTION_LABELS = ["10%", "25%", "50%", "75%", "100%"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create the data-efficiency F1 plot.")
    parser.add_argument(
        "--data-efficiency-csv",
        type=Path,
        default=Path("outputs/metrics_data_efficiency.csv"),
        help="CSV containing 10%, 25%, 50%, and 75% data-efficiency runs.",
    )
    parser.add_argument(
        "--final-csv",
        type=Path,
        default=Path("outputs/metrics_final.csv"),
        help="CSV containing final benchmark runs. Seed 14 is used as the 100% point.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("figures"),
        help="Directory where figure files will be written.",
    )
    parser.add_argument(
        "--basename",
        default="data_efficiency_f1",
        help="Output filename without extension.",
    )
    parser.add_argument(
        "--full-data-seed",
        default="14",
        help="Seed from the final benchmark CSV to use as the 100% training-data point.",
    )
    return parser.parse_args()


def load_values(data_efficiency_csv: Path, final_csv: Path, full_data_seed: str) -> dict[tuple[str, str, float], float]:
    values: dict[tuple[str, str, float], float] = {}

    with data_efficiency_csv.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            key = (row["model_name"], row["entity_types"], float(row["train_fraction"]))
            values[key] = float(row["test_f1"])

    with final_csv.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["seed"] != full_data_seed:
                continue
            key = (row["model_name"], row["entity_types"], 1.0)
            values[key] = float(row["test_f1"])

    return values


def make_plot(values: dict[tuple[str, str, float], float], output_dir: Path, basename: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)

    for ax, (entity_key, entity_label) in zip(axes, ENTITIES):
        for model_key, model_label in MODELS:
            y_values = [values[(model_key, entity_key, fraction)] for fraction in FRACTIONS]
            ax.plot(FRACTION_LABELS, y_values, marker="o", linewidth=2, label=model_label)

        ax.set_title(entity_label)
        ax.set_xlabel("Training data")
        ax.grid(True, axis="y", alpha=0.3)
        ax.set_ylim(0.1, 0.75)

    axes[0].set_ylabel("Test F1")
    axes[-1].legend(loc="lower right", fontsize=8)

    fig.suptitle("Data Efficiency by Entity Type", y=1.03)
    fig.tight_layout()

    fig.savefig(output_dir / f"{basename}.pdf", bbox_inches="tight")
    fig.savefig(output_dir / f"{basename}.png", dpi=300, bbox_inches="tight")


def main() -> None:
    args = parse_args()
    values = load_values(args.data_efficiency_csv, args.final_csv, args.full_data_seed)
    make_plot(values, args.output_dir, args.basename)
    print(f"Wrote {args.output_dir / (args.basename + '.pdf')}")
    print(f"Wrote {args.output_dir / (args.basename + '.png')}")


if __name__ == "__main__":
    main()
