#!/usr/bin/env python3
"""Run saved Dutch clinical NER models on new text.

The script loads the separately trained disease, symptom, and treatment models,
converts their BIO tag predictions back into character spans, and prints one
merged list of predicted entities.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

import train_medroberta_dutch_ner as training


@dataclass
class PredictedEntity:
    """One model-predicted entity span in the original input text."""

    label: str
    text: str
    start_char: int
    end_char: int
    model: str


DEFAULT_MODEL_PATHS = {
    # The treatment model is trained from the procedure folder, but exposed as
    # treatment in the CLI/reporting language.
    "disease": Path("outputs/medroberta-nl-disease-only"),
    "symptom": Path("outputs/medroberta-nl-symptom-only"),
    "treatment": Path("outputs/medroberta-nl-treatment-only"),
}


def add_model_path_args(parser: argparse.ArgumentParser) -> None:
    """Add command-line options for entity-specific model directories."""

    parser.add_argument(
        "--disease-model-dir",
        type=Path,
        default=DEFAULT_MODEL_PATHS["disease"],
        help="Path to the saved disease model directory.",
    )
    parser.add_argument(
        "--symptom-model-dir",
        type=Path,
        default=DEFAULT_MODEL_PATHS["symptom"],
        help="Path to the saved symptom model directory.",
    )
    parser.add_argument(
        "--treatment-model-dir",
        type=Path,
        default=DEFAULT_MODEL_PATHS["treatment"],
        help="Path to the saved treatment/procedure model directory.",
    )


def model_paths_from_args(args: argparse.Namespace) -> dict[str, Path]:
    """Build the model-path mapping from parsed command-line arguments."""

    return {
        "disease": args.disease_model_dir,
        "symptom": args.symptom_model_dir,
        "treatment": args.treatment_model_dir,
    }


def get_torch_device() -> torch.device:
    """Prefer CUDA on clusters, then Apple MPS, then CPU."""

    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def parse_args() -> argparse.Namespace:
    """Read command-line settings for input text and optional JSON output."""

    parser = argparse.ArgumentParser(
        description="Run Dutch clinical NER using the separate disease, symptom, and treatment models."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--text", help="Raw Dutch clinical text to analyze.")
    group.add_argument("--text-file", type=Path, help="Path to a UTF-8 text file to analyze.")
    add_model_path_args(parser)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional path to save the merged predictions as JSON.",
    )
    return parser.parse_args()


def load_text(args: argparse.Namespace) -> str:
    """Load text either directly from `--text` or from `--text-file`."""

    if args.text is not None:
        return args.text
    return args.text_file.read_text(encoding="utf-8")


def spans_from_tags(tokens: list[str], tags: list[str], offsets: list[tuple[int, int]], text: str, model_name: str) -> list[PredictedEntity]:
    """Convert word-level BIO tags back into character-offset spans."""

    entities: list[PredictedEntity] = []
    active_label: str | None = None
    start_word: int | None = None

    def flush(end_word: int) -> None:
        """Close the active predicted span and add it to the output list."""

        nonlocal active_label, start_word
        if active_label is None or start_word is None:
            return
        start_char = offsets[start_word][0]
        end_char = offsets[end_word][1]
        entities.append(
            PredictedEntity(
                label=active_label,
                text=text[start_char:end_char],
                start_char=start_char,
                end_char=end_char,
                model=model_name,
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
            # A new beginning tag ends any previous active entity.
            flush(word_index - 1)
            active_label = label
            start_word = word_index
        elif prefix == "I":
            if active_label != label or start_word is None:
                # Recover gracefully from an unexpected I- tag by starting a
                # new span instead of crashing during inference.
                flush(word_index - 1)
                active_label = label
                start_word = word_index
    flush(len(tags) - 1)
    return entities


def predict_with_model(text: str, model_name: str, model_dir: Path, max_length: int, device: torch.device) -> list[PredictedEntity]:
    """Load one saved model and return its predicted spans for the input text."""

    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForTokenClassification.from_pretrained(model_dir).to(device)
    model.eval()

    tokens, offsets = training.tokenize_with_offsets(text)
    encoded = tokenizer(
        tokens,
        is_split_into_words=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    word_ids = encoded.word_ids(batch_index=0)
    model_inputs = {key: value.to(device) for key, value in encoded.items()}

    with torch.no_grad():
        logits = model(**model_inputs).logits
    predicted_tags = training.decode_word_tags_from_subtoken_logits(logits, word_ids, model.config.id2label)

    token_slice = tokens[: len(predicted_tags)]
    offset_slice = offsets[: len(predicted_tags)]
    return spans_from_tags(token_slice, predicted_tags, offset_slice, text, model_name=model_name)


def main() -> None:
    """Run every saved entity-specific model and print merged predictions."""

    args = parse_args()
    text = load_text(args)
    device = get_torch_device()
    model_paths = model_paths_from_args(args)

    merged_entities: list[PredictedEntity] = []
    for model_name, model_dir in model_paths.items():
        merged_entities.extend(
            predict_with_model(
                text=text,
                model_name=model_name,
                model_dir=model_dir,
                max_length=args.max_length,
                device=device,
            )
        )

    merged_entities.sort(key=lambda entity: (entity.start_char, entity.end_char, entity.label))

    print("Predicted entities:")
    if not merged_entities:
        print("  none")
    for entity in merged_entities:
        print(
            f"  - [{entity.label}] {entity.text} "
            f"(chars {entity.start_char}-{entity.end_char}, model={entity.model})"
        )

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(
            json.dumps([asdict(entity) for entity in merged_entities], indent=2, ensure_ascii=False),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
