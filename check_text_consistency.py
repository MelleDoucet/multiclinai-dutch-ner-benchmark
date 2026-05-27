#!/usr/bin/env python3
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Check whether disease/symptom/procedure text files are identical by note ID."
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("MultiClinAI-training+NER_test_bg_v1.2.1_260320"),
        help="Root of the local 1.2.1 dataset folder.",
    )
    parser.add_argument(
        "--language",
        required=True,
        help="Language code, e.g. nl, es, en.",
    )
    parser.add_argument(
        "--family",
        choices=["MultiClinNER", "MultiClinCorpus"],
        default="MultiClinNER",
        help="Dataset family to inspect.",
    )
    parser.add_argument(
        "--show-mismatches",
        action="store_true",
        help="Print mismatched note IDs.",
    )
    return parser.parse_args()

def resolve_train_root(dataset_root: Path, family: str, language: str) -> Path:
    train_root = dataset_root / family / f"{family}-{language}" / f"{family}-{language}-train"
    if not train_root.exists():
        raise FileNotFoundError(f"Could not find train folder: {train_root}")
    return train_root


def load_texts(train_root: Path, family: str, language: str, label: str) -> dict[str, str]:
    txt_dir = train_root / f"{family}-{language}-train-{label}" / "txt"
    if not txt_dir.exists():
        raise FileNotFoundError(f"Missing txt directory: {txt_dir}")

    mapping: dict[str, str] = {}
    for path in sorted(txt_dir.glob("*.txt")):
        note_id = path.stem.rsplit("-", 1)[-1]
        mapping[note_id] = path.read_text(encoding="utf-8")
    return mapping


def main() -> None:
    args = parse_args()
    labels = ["disease", "symptom", "procedure"]
    train_root = resolve_train_root(args.dataset_root, args.family, args.language)

    texts = {
        label: load_texts(train_root, args.family, args.language, label)
        for label in labels
    }
    shared_ids = sorted(set.intersection(*(set(texts[label]) for label in labels)))

    summary = Counter()
    pairwise = Counter()
    mismatches: list[str] = []

    for note_id in shared_ids:
        versions = {label: texts[label][note_id] for label in labels}
        summary[len(set(versions.values()))] += 1
        for left, right in [("disease", "symptom"), ("disease", "procedure"), ("symptom", "procedure")]:
            pairwise[(left, right, versions[left] == versions[right])] += 1
        if len(set(versions.values())) != 1:
            mismatches.append(note_id)

    print(f"train_root: {train_root}")
    print(f"total_note_ids: {len(shared_ids)}")
    print(f"all_three_same: {summary[1]}")
    print(f"exactly_two_versions: {summary[2]}")
    print(f"three_versions: {summary[3]}")
    print(f"not_all_same: {len(shared_ids) - summary[1]}")
    print("pairwise_equal_counts:")
    for left, right in [("disease", "symptom"), ("disease", "procedure"), ("symptom", "procedure")]:
        equal_count = pairwise[(left, right, True)]
        diff_count = pairwise[(left, right, False)]
        print(f"  {left} vs {right}: equal={equal_count} different={diff_count}")

    if args.show_mismatches:
        print("mismatch_note_ids:")
        for note_id in mismatches:
            print(note_id)


if __name__ == "__main__":
    main()
