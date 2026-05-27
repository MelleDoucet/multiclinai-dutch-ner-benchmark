#!/usr/bin/env python3
"""Aggregate span-level NER error categories from saved prediction files."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path


MODEL_LABELS = {
    "medroberta": "MedRoBERTa.nl",
    "robbert": "RobBERT v2",
    "xlmr": "XLM-RoBERTa",
    "bioclinical_modernbert": "BioClinical ModernBERT",
}

ENTITY_LABELS = {
    "disease": "DISEASE",
    "symptom": "SYMPTOM",
    "treatment": "PROCEDURE",
    "procedure": "PROCEDURE",
}


@dataclass(frozen=True)
class Span:
    label: str
    start: int
    end: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aggregate NER error categories from test_predictions.json files.")
    parser.add_argument(
        "--final-root",
        type=Path,
        default=Path("outputs/final"),
        help="Root containing final model/entity/seed output folders.",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=Path("outputs/error_analysis_final.csv"),
        help="CSV path for aggregated error-analysis results.",
    )
    return parser.parse_args()


def spans_from_bio(tags: list[str]) -> list[Span]:
    spans: list[Span] = []
    active_label: str | None = None
    start: int | None = None

    def flush(end: int) -> None:
        nonlocal active_label, start
        if active_label is None or start is None:
            return
        spans.append(Span(active_label, start, end))
        active_label = None
        start = None

    for index, tag in enumerate(tags):
        if tag == "O":
            flush(index - 1)
            continue

        prefix, label = tag.split("-", 1)
        if prefix == "B":
            flush(index - 1)
            active_label = label
            start = index
        elif prefix == "I":
            if active_label != label or start is None:
                flush(index - 1)
                active_label = label
                start = index
        else:
            raise ValueError(f"Unexpected BIO tag: {tag}")

    flush(len(tags) - 1)
    return spans


def overlaps(left: Span, right: Span) -> bool:
    return left.label == right.label and left.start <= right.end and right.start <= left.end


def exact_match(left: Span, right: Span) -> bool:
    return left.label == right.label and left.start == right.start and left.end == right.end


def classify_document(gold_spans: list[Span], predicted_spans: list[Span]) -> Counter:
    counts: Counter = Counter()
    counts["gold_spans"] = len(gold_spans)
    counts["predicted_spans"] = len(predicted_spans)

    matched_prediction_indices: set[int] = set()

    for gold in gold_spans:
        exact_indices = [
            index for index, predicted in enumerate(predicted_spans) if index not in matched_prediction_indices and exact_match(gold, predicted)
        ]
        if exact_indices:
            matched_prediction_indices.add(exact_indices[0])
            counts["exact_matches"] += 1
            continue

        overlap_indices = [
            index for index, predicted in enumerate(predicted_spans) if index not in matched_prediction_indices and overlaps(gold, predicted)
        ]
        if overlap_indices:
            matched_prediction_indices.add(overlap_indices[0])
            counts["boundary_mismatches"] += 1
            continue

        counts["missed_annotations"] += 1

    for index, predicted in enumerate(predicted_spans):
        if index in matched_prediction_indices:
            continue
        if not any(overlaps(predicted, gold) for gold in gold_spans):
            counts["spurious_false_positives"] += 1
        else:
            counts["extra_overlapping_predictions"] += 1

    return counts


def prediction_files(final_root: Path) -> list[Path]:
    files = []
    for model_key in MODEL_LABELS:
        files.extend((final_root / model_key).glob("*/*/test_predictions.json"))
    return sorted(files)


def key_from_path(path: Path) -> tuple[str, str, str]:
    seed = path.parent.name.removeprefix("seed_")
    entity = path.parent.parent.name
    model = path.parent.parent.parent.name
    return MODEL_LABELS[model], ENTITY_LABELS[entity], seed


def rate(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def main() -> None:
    args = parse_args()
    aggregate: dict[tuple[str, str], Counter] = defaultdict(Counter)
    seeds_seen: dict[tuple[str, str], set[str]] = defaultdict(set)

    for path in prediction_files(args.final_root):
        model, entity, seed = key_from_path(path)
        seeds_seen[(model, entity)].add(seed)
        rows = json.loads(path.read_text(encoding="utf-8"))
        for row in rows:
            gold_spans = spans_from_bio(row["gold_tags"])
            predicted_spans = spans_from_bio(row["predicted_tags"])
            aggregate[(model, entity)].update(classify_document(gold_spans, predicted_spans))

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "model",
        "entity",
        "seeds",
        "gold_spans",
        "predicted_spans",
        "exact_matches",
        "boundary_mismatches",
        "missed_annotations",
        "spurious_false_positives",
        "extra_overlapping_predictions",
        "exact_match_rate_gold",
        "boundary_mismatch_rate_gold",
        "missed_annotation_rate_gold",
        "spurious_false_positive_rate_predicted",
    ]
    with args.output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for model in MODEL_LABELS.values():
            for entity in ["DISEASE", "SYMPTOM", "PROCEDURE"]:
                counts = aggregate[(model, entity)]
                writer.writerow(
                    {
                        "model": model,
                        "entity": entity,
                        "seeds": "+".join(sorted(seeds_seen[(model, entity)])),
                        "gold_spans": counts["gold_spans"],
                        "predicted_spans": counts["predicted_spans"],
                        "exact_matches": counts["exact_matches"],
                        "boundary_mismatches": counts["boundary_mismatches"],
                        "missed_annotations": counts["missed_annotations"],
                        "spurious_false_positives": counts["spurious_false_positives"],
                        "extra_overlapping_predictions": counts["extra_overlapping_predictions"],
                        "exact_match_rate_gold": rate(counts["exact_matches"], counts["gold_spans"]),
                        "boundary_mismatch_rate_gold": rate(counts["boundary_mismatches"], counts["gold_spans"]),
                        "missed_annotation_rate_gold": rate(counts["missed_annotations"], counts["gold_spans"]),
                        "spurious_false_positive_rate_predicted": rate(
                            counts["spurious_false_positives"], counts["predicted_spans"]
                        ),
                    }
                )

    print(f"Wrote {args.output_csv}")


if __name__ == "__main__":
    main()
