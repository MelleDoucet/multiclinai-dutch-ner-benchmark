#!/usr/bin/env python3
"""Audit how much NER data is lost at different tokenizer max lengths.

The training script truncates examples after `--max-length` model subtokens.
This helper measures how often that happens and how many annotated entities are
fully visible, partially visible, or completely beyond the cutoff.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer

import train_medroberta_dutch_ner as training


@dataclass(frozen=True)
class EntitySpan:
    """One BIO entity represented as inclusive word-index boundaries."""

    label: str
    start_word: int
    end_word: int


def parse_args() -> argparse.Namespace:
    """Read command-line settings for the truncation audit."""

    parser = argparse.ArgumentParser(
        description="Measure document/entity truncation caused by tokenizer max_length settings."
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("MultiClinAI-training+NER_test_bg_v1.2.1_260320/MultiClinNER/MultiClinNER-nl/MultiClinNER-nl-train"),
        help="Dutch MultiClinNER train root containing disease, symptom, and procedure folders.",
    )
    parser.add_argument(
        "--model-name",
        default="CLTL/MedRoBERTa.nl",
        help="Hugging Face model name or local tokenizer path.",
    )
    parser.add_argument(
        "--entity-types",
        nargs="+",
        choices=["disease", "symptom", "procedure", "treatment"],
        default=["disease", "symptom", "procedure"],
    )
    parser.add_argument(
        "--max-lengths",
        nargs="+",
        type=int,
        default=[128, 256, 384, 512],
        help="One or more max_length values to audit.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional path for a detailed JSON report.",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=None,
        help="Optional path for a compact CSV summary.",
    )
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Pass through to Hugging Face tokenizer loading when needed.",
    )
    parser.add_argument(
        "--no-add-prefix-space",
        action="store_true",
        help="Disable add_prefix_space=True when loading RoBERTa-style tokenizers.",
    )
    return parser.parse_args()


def spans_from_bio(tags: list[str]) -> list[EntitySpan]:
    """Convert word-level BIO tags into entity spans."""

    spans: list[EntitySpan] = []
    active_label: str | None = None
    start_word: int | None = None

    def flush(end_word: int) -> None:
        nonlocal active_label, start_word
        if active_label is None or start_word is None:
            return
        spans.append(EntitySpan(active_label, start_word, end_word))
        active_label = None
        start_word = None

    for index, tag in enumerate(tags):
        if tag == "O":
            flush(index - 1)
            continue
        prefix, label = tag.split("-", 1)
        if prefix == "B":
            flush(index - 1)
            active_label = label
            start_word = index
        elif prefix == "I":
            if active_label != label or start_word is None:
                flush(index - 1)
                active_label = label
                start_word = index
        else:
            raise ValueError(f"Unexpected BIO tag: {tag}")
    flush(len(tags) - 1)
    return spans


def covered_word_count(tokenizer: Any, tokens: list[str], max_length: int | None) -> tuple[int, int]:
    """Return the number of represented words and encoded subtokens."""

    encoded = tokenizer(
        tokens,
        is_split_into_words=True,
        truncation=max_length is not None,
        max_length=max_length,
    )
    word_ids = encoded.word_ids()
    represented_words = {word_id for word_id in word_ids if word_id is not None}
    return len(represented_words), len(encoded["input_ids"])


def audit_length(examples: list[training.DocumentExample], tokenizer: Any, max_length: int) -> dict[str, Any]:
    """Compute truncation stats for one max_length value."""

    docs = len(examples)
    truncated_docs = 0
    total_entities = 0
    fully_visible_entities = 0
    partially_visible_entities = 0
    dropped_entities = 0
    entities_by_label = defaultdict(lambda: Counter(total=0, full=0, partial=0, dropped=0))
    subtoken_lengths: list[int] = []
    word_lengths: list[int] = []

    for example in examples:
        word_count = len(example.tokens)
        visible_words, _ = covered_word_count(tokenizer, example.tokens, max_length)
        _, full_subtoken_length = covered_word_count(tokenizer, example.tokens, None)
        word_lengths.append(word_count)
        subtoken_lengths.append(full_subtoken_length)

        if visible_words < word_count:
            truncated_docs += 1

        for span in spans_from_bio(example.tags):
            total_entities += 1
            entities_by_label[span.label]["total"] += 1
            if span.end_word < visible_words:
                fully_visible_entities += 1
                entities_by_label[span.label]["full"] += 1
            elif span.start_word < visible_words <= span.end_word:
                partially_visible_entities += 1
                entities_by_label[span.label]["partial"] += 1
            else:
                dropped_entities += 1
                entities_by_label[span.label]["dropped"] += 1

    def pct(numerator: int, denominator: int) -> float:
        return numerator / denominator if denominator else 0.0

    return {
        "max_length": max_length,
        "documents": docs,
        "truncated_documents": truncated_docs,
        "truncated_document_rate": pct(truncated_docs, docs),
        "entities": total_entities,
        "fully_visible_entities": fully_visible_entities,
        "partially_visible_entities": partially_visible_entities,
        "dropped_entities": dropped_entities,
        "affected_entities": partially_visible_entities + dropped_entities,
        "affected_entity_rate": pct(partially_visible_entities + dropped_entities, total_entities),
        "dropped_entity_rate": pct(dropped_entities, total_entities),
        "max_words": max(word_lengths) if word_lengths else 0,
        "max_subtokens": max(subtoken_lengths) if subtoken_lengths else 0,
        "entities_by_label": {label: dict(counts) for label, counts in sorted(entities_by_label.items())},
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write a compact summary table."""

    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "max_length",
        "documents",
        "truncated_documents",
        "truncated_document_rate",
        "entities",
        "affected_entities",
        "affected_entity_rate",
        "dropped_entities",
        "dropped_entity_rate",
        "max_words",
        "max_subtokens",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row[field] for field in fields})


def main() -> None:
    """Run the max_length audit and print a compact report."""

    args = parse_args()
    tokenizer_kwargs = {"trust_remote_code": args.trust_remote_code}
    if not args.no_add_prefix_space:
        tokenizer_kwargs["add_prefix_space"] = True
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, **tokenizer_kwargs)

    examples = training.load_examples(args.data_root, args.entity_types)
    summaries = [audit_length(examples, tokenizer, max_length) for max_length in args.max_lengths]

    print(f"Loaded {len(examples)} examples across {len({example.group_id for example in examples})} note groups.")
    print(f"Tokenizer: {args.model_name}")
    print()
    print("max_len  trunc_docs  trunc_doc_%  affected_entities  affected_%  dropped_entities  dropped_%")
    for summary in summaries:
        print(
            f"{summary['max_length']:>7}  "
            f"{summary['truncated_documents']:>10}/{summary['documents']:<5}  "
            f"{summary['truncated_document_rate'] * 100:>10.2f}  "
            f"{summary['affected_entities']:>17}/{summary['entities']:<6}  "
            f"{summary['affected_entity_rate'] * 100:>9.2f}  "
            f"{summary['dropped_entities']:>16}  "
            f"{summary['dropped_entity_rate'] * 100:>9.2f}"
        )

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(
            json.dumps(
                {
                    "data_root": str(args.data_root),
                    "model_name": args.model_name,
                    "entity_types": args.entity_types,
                    "examples": len(examples),
                    "groups": len({example.group_id for example in examples}),
                    "summaries": summaries,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
    if args.output_csv is not None:
        write_csv(args.output_csv, summaries)


if __name__ == "__main__":
    main()
