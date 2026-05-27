#!/usr/bin/env python3
"""Show readable validation examples for saved Dutch clinical NER models.

This script is a debugging/reporting helper: it recreates the validation split,
runs saved models, and prints a few exact-match and non-exact-match examples.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

import train_medroberta_dutch_ner as training


@dataclass
class Span:
    """A word-index span plus its readable text for display in reports."""

    label: str
    start_word: int
    end_word: int
    text: str


@dataclass
class ExampleResult:
    """Gold/predicted comparison for one validation document."""

    doc_id: str
    source_dir: str
    gold_spans: list[Span]
    predicted_spans: list[Span]
    exact_match: bool
    false_positives: list[Span]
    false_negatives: list[Span]


DEFAULT_MODEL_SPECS = {
    # The complete model predicts all labels together. The other models are
    # separate one-label-family models trained on their corresponding folders.
    "complete": {
        "model_dir": Path("outputs/medroberta-nl-clinical-ner-85-15"),
        "entity_types": ["disease", "symptom", "treatment"],
    },
    "disease": {
        "model_dir": Path("outputs/medroberta-nl-disease-only"),
        "entity_types": ["disease"],
    },
    "symptom": {
        "model_dir": Path("outputs/medroberta-nl-symptom-only"),
        "entity_types": ["symptom"],
    },
    "treatment": {
        "model_dir": Path("outputs/medroberta-nl-treatment-only"),
        "entity_types": ["treatment"],
    },
}


def add_model_path_args(parser: argparse.ArgumentParser) -> None:
    """Add command-line options for saved model directories."""

    parser.add_argument(
        "--complete-model-dir",
        type=Path,
        default=DEFAULT_MODEL_SPECS["complete"]["model_dir"],
        help="Path to the saved all-label model directory.",
    )
    parser.add_argument(
        "--disease-model-dir",
        type=Path,
        default=DEFAULT_MODEL_SPECS["disease"]["model_dir"],
        help="Path to the saved disease model directory.",
    )
    parser.add_argument(
        "--symptom-model-dir",
        type=Path,
        default=DEFAULT_MODEL_SPECS["symptom"]["model_dir"],
        help="Path to the saved symptom model directory.",
    )
    parser.add_argument(
        "--treatment-model-dir",
        type=Path,
        default=DEFAULT_MODEL_SPECS["treatment"]["model_dir"],
        help="Path to the saved treatment/procedure model directory.",
    )


def model_specs_from_args(args: argparse.Namespace) -> dict[str, dict]:
    """Build the model spec mapping from parsed command-line arguments."""

    specs = {
        model_name: {
            "model_dir": spec["model_dir"],
            "entity_types": spec["entity_types"],
        }
        for model_name, spec in DEFAULT_MODEL_SPECS.items()
    }
    specs["complete"]["model_dir"] = args.complete_model_dir
    specs["disease"]["model_dir"] = args.disease_model_dir
    specs["symptom"]["model_dir"] = args.symptom_model_dir
    specs["treatment"]["model_dir"] = args.treatment_model_dir
    return specs


def get_torch_device() -> torch.device:
    """Prefer CUDA on clusters, then Apple MPS, then CPU."""

    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def parse_args() -> argparse.Namespace:
    """Read command-line settings for model selection and report output."""

    parser = argparse.ArgumentParser(
        description="Show correct and incorrect validation examples for saved Dutch clinical NER models."
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("MultiClinAI-training+NER_test_bg_v1.2.1_260320/MultiClinNER/MultiClinNER-nl/MultiClinNER-nl-train"),
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=list(DEFAULT_MODEL_SPECS),
        default=["complete", "disease", "symptom", "treatment"],
        help="Which saved models to inspect.",
    )
    add_model_path_args(parser)
    parser.add_argument("--validation-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=14)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument(
        "--examples-per-group",
        type=int,
        default=3,
        help="How many correct and incorrect examples to show for each model.",
    )
    parser.add_argument(
        "--output-file",
        type=Path,
        default=Path("outputs/model_example_report.txt"),
        help="Optional report file path.",
    )
    return parser.parse_args()


def decode_word_level_predictions(example: training.DocumentExample, tokenizer, model, max_length: int) -> list[str]:
    """Run a saved model and reduce subword predictions back to word tags."""

    encoded = tokenizer(
        example.tokens,
        is_split_into_words=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    word_ids = encoded.word_ids(batch_index=0)
    model_inputs = {key: value.to(model.device) for key, value in encoded.items()}
    with torch.no_grad():
        logits = model(**model_inputs).logits
    return training.decode_word_tags_from_subtoken_logits(logits, word_ids, model.config.id2label)


def spans_from_tags(tokens: list[str], tags: list[str], offsets: list[tuple[int, int]], text: str) -> list[Span]:
    """Convert word-level BIO tags into display spans."""

    spans: list[Span] = []
    active_label: str | None = None
    start_word: int | None = None

    def flush(end_word: int) -> None:
        """Close the active span, if there is one."""

        nonlocal active_label, start_word
        if active_label is None or start_word is None:
            return
        char_start = offsets[start_word][0]
        char_end = offsets[end_word][1]
        spans.append(
            Span(
                label=active_label,
                start_word=start_word,
                end_word=end_word,
                text=text[char_start:char_end],
            )
        )
        active_label = None
        start_word = None

    for word_index, tag in enumerate(tags):
        if tag == "O":
            flush(word_index - 1)
            continue
        prefix, label = tag.split("-", 1)
        if prefix == "B":
            # New entity starts; close the previous one first.
            flush(word_index - 1)
            active_label = label
            start_word = word_index
        elif prefix == "I":
            if active_label != label or start_word is None:
                # Treat malformed I- tags as the start of a new span so the
                # report can still show what the model produced.
                flush(word_index - 1)
                active_label = label
                start_word = word_index
        else:
            raise ValueError(f"Unexpected tag: {tag}")
    flush(len(tags) - 1)
    return spans


def span_key(span: Span) -> tuple[str, int, int]:
    """Create an exact-match key for span comparison."""

    return (span.label, span.start_word, span.end_word)


def evaluate_examples(
    examples: Iterable[training.DocumentExample],
    tokenizer,
    model,
    max_length: int,
) -> list[ExampleResult]:
    """Compare model predictions with gold tags for each validation example."""

    results: list[ExampleResult] = []
    for example in examples:
        text = example.text_path.read_text(encoding="utf-8")
        _, offsets = training.tokenize_with_offsets(text)
        predicted_tags = decode_word_level_predictions(example, tokenizer, model, max_length=max_length)
        gold_tags = example.tags[: len(predicted_tags)]
        token_slice = example.tokens[: len(predicted_tags)]
        offset_slice = offsets[: len(predicted_tags)]

        gold_spans = spans_from_tags(token_slice, gold_tags, offset_slice, text)
        predicted_spans = spans_from_tags(token_slice, predicted_tags, offset_slice, text)
        gold_map = {span_key(span): span for span in gold_spans}
        predicted_map = {span_key(span): span for span in predicted_spans}

        # Exact match here means same label plus same start/end word indexes.
        false_positives = [predicted_map[key] for key in predicted_map.keys() - gold_map.keys()]
        false_negatives = [gold_map[key] for key in gold_map.keys() - predicted_map.keys()]
        results.append(
            ExampleResult(
                doc_id=example.doc_id,
                source_dir=example.source_dir,
                gold_spans=gold_spans,
                predicted_spans=predicted_spans,
                exact_match=not false_positives and not false_negatives,
                false_positives=sorted(false_positives, key=span_key),
                false_negatives=sorted(false_negatives, key=span_key),
            )
        )
    return results


def format_spans(spans: list[Span]) -> str:
    """Format spans as a compact human-readable string."""

    if not spans:
        return "none"
    return "; ".join(f"{span.label}: {span.text}" for span in spans)


def select_examples(results: list[ExampleResult], examples_per_group: int) -> tuple[list[ExampleResult], list[ExampleResult]]:
    """Choose representative correct and incorrect examples for the report."""

    correct = [
        result for result in results if result.exact_match and (result.gold_spans or result.predicted_spans)
    ]
    correct.sort(key=lambda result: (-len(result.gold_spans), result.doc_id))

    incorrect = [result for result in results if not result.exact_match]
    incorrect.sort(
        key=lambda result: (
            -(len(result.false_positives) + len(result.false_negatives)),
            -len(result.gold_spans),
            result.doc_id,
        )
    )
    return correct[:examples_per_group], incorrect[:examples_per_group]


def build_report_section(model_name: str, results: list[ExampleResult], examples_per_group: int) -> str:
    """Build the text report section for one model."""

    correct, incorrect = select_examples(results, examples_per_group)
    lines = [f"=== {model_name.upper()} MODEL ===", ""]

    lines.append("Correct examples:")
    if not correct:
        lines.append("  none found")
    for index, result in enumerate(correct, start=1):
        lines.append(f"  {index}. {result.doc_id} ({result.source_dir})")
        lines.append(f"     Gold: {format_spans(result.gold_spans)}")
        lines.append(f"     Pred: {format_spans(result.predicted_spans)}")

    lines.append("")
    lines.append("Incorrect examples:")
    if not incorrect:
        lines.append("  none found")
    for index, result in enumerate(incorrect, start=1):
        lines.append(f"  {index}. {result.doc_id} ({result.source_dir})")
        lines.append(f"     Gold: {format_spans(result.gold_spans)}")
        lines.append(f"     Pred: {format_spans(result.predicted_spans)}")
        lines.append(f"     False negatives: {format_spans(result.false_negatives)}")
        lines.append(f"     False positives: {format_spans(result.false_positives)}")

    lines.append("")
    return "\n".join(lines)


def main() -> None:
    """Run selected saved models and write the example report."""

    args = parse_args()
    device = get_torch_device()
    model_specs = model_specs_from_args(args)

    sections: list[str] = []
    for model_name in args.models:
        spec = model_specs[model_name]
        model_dir = spec["model_dir"]
        entity_types = spec["entity_types"]

        examples = training.load_examples(args.data_root, entity_types)
        split_examples = training.grouped_split(
            examples,
            validation_ratio=args.validation_ratio,
            test_ratio=args.test_ratio,
            seed=args.seed,
        )
        validation_examples = split_examples["validation"]

        tokenizer = AutoTokenizer.from_pretrained(model_dir)
        model = AutoModelForTokenClassification.from_pretrained(model_dir).to(device)
        model.eval()

        results = evaluate_examples(
            validation_examples,
            tokenizer=tokenizer,
            model=model,
            max_length=args.max_length,
        )
        sections.append(build_report_section(model_name, results, args.examples_per_group))

    report = "\n".join(sections)
    print(report)

    args.output_file.parent.mkdir(parents=True, exist_ok=True)
    args.output_file.write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
