#!/usr/bin/env python3
"""Fine-tune a Dutch transformer model for clinical named entity recognition.

The script reads BRAT-style `.txt`/`.ann` file pairs, converts annotated
character spans into BIO token labels, then trains a Hugging Face token
classification model.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


# BRAT text-bound entity line, for example:
# T26    PROCEDURE 197 218    Lichamelijk onderzoek
ENTITY_LINE_PATTERN = re.compile(r"^(T\d+)\t([A-Z_]+) (\d+) (\d+)\t(.*)$")

# Simple word/punctuation tokenizer used before Hugging Face subword tokenization.
WORD_PATTERN = re.compile(r"\w+|[^\w\s]", flags=re.UNICODE)

# Filenames end with a numeric note id; it is used to keep related examples in
# the same train/validation/test split.
GROUP_ID_PATTERN = re.compile(r"(\d+)$")


@dataclass(frozen=True)
class Entity:
    """One annotated entity read from a BRAT `.ann` file."""

    label: str
    start: int
    end: int
    text: str


@dataclass(frozen=True)
class DocumentExample:
    """One text file after converting its annotations to word-level BIO tags."""

    doc_id: str
    group_id: str
    source_dir: str
    text_path: Path
    ann_path: Path
    tokens: list[str]
    tags: list[str]
    dropped_overlaps: int


def parse_args() -> argparse.Namespace:
    """Read command-line settings for data loading, training, and output."""

    parser = argparse.ArgumentParser(
        description="Fine-tune MedRoBERTa.nl on Dutch clinical NER data stored as BRAT .txt/.ann pairs."
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("MultiClinAI-training+NER_test_bg_v1.2.1_260320/MultiClinNER/MultiClinNER-nl/MultiClinNER-nl-train"),
        help="Root folder containing the Dutch train subfolders for disease, symptom, and procedure.",
    )
    parser.add_argument(
        "--model-name",
        default="CLTL/MedRoBERTa.nl",
        help="Hugging Face model name or local path for the encoder.",
    )
    parser.add_argument(
        "--entity-types",
        nargs="+",
        choices=["disease", "symptom", "procedure", "treatment"],
        default=["disease", "symptom", "procedure"],
        help="Which Dutch entity subfolders to include. Example: --entity-types disease. 'treatment' is an alias for 'procedure'.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/medroberta-nl-clinical-ner"))
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument(
        "--chunking",
        choices=["none", "sentence"],
        default="none",
        help=(
            "How to handle examples longer than --max-length. "
            "'none' keeps the previous truncation behavior. "
            "'sentence' splits documents into sentence-boundary chunks before tokenization."
        ),
    )
    parser.add_argument("--learning-rate", type=float, default=3e-5)
    parser.add_argument("--train-batch-size", type=int, default=8)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--num-train-epochs", type=float, default=5.0)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--logging-steps", type=int, default=25)
    parser.add_argument("--eval-strategy", choices=["no", "steps", "epoch"], default="epoch")
    parser.add_argument("--save-strategy", choices=["no", "steps", "epoch"], default="epoch")
    parser.add_argument("--save-total-limit", type=int, default=2)
    parser.add_argument("--seed", type=int, default=14)
    parser.add_argument("--validation-ratio", type=float, default=0.1)
    parser.add_argument("--test-ratio", type=float, default=0.1)
    parser.add_argument(
        "--train-fraction",
        type=float,
        default=1.0,
        help=(
            "Fraction of training note groups to keep after creating the train/validation/test split. "
            "Use values such as 0.1, 0.25, 0.5, 0.75, or 1.0 for data-efficiency experiments. "
            "Validation and test splits are not changed."
        ),
    )
    parser.add_argument(
        "--report-to",
        default="none",
        help="Transformers report_to value, e.g. none, tensorboard, wandb.",
    )
    parser.add_argument(
        "--fp16",
        action="store_true",
        help="Enable fp16 training when supported by your hardware.",
    )
    parser.add_argument(
        "--bf16",
        action="store_true",
        help="Enable bf16 training when supported by your hardware.",
    )
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Pass through to Hugging Face tokenizer/model loading when needed.",
    )
    parser.add_argument(
        "--no-add-prefix-space",
        action="store_true",
        help="Do not pass add_prefix_space=True when loading the tokenizer.",
    )
    parser.add_argument(
        "--save-predictions",
        action="store_true",
        help="Write test-set predictions to JSON after evaluation.",
    )
    parser.add_argument(
        "--metrics-csv",
        type=Path,
        default=None,
        help="Optional CSV file to append one row of validation/test metrics for this run.",
    )
    return parser.parse_args()


def normalize_entity_types(entity_types: list[str]) -> list[str]:
    """Normalize user-facing entity aliases to dataset folder names."""

    normalized = ["procedure" if entity_type == "treatment" else entity_type for entity_type in entity_types]
    return list(dict.fromkeys(normalized))


def find_label_directories(data_root: Path, entity_types: list[str]) -> list[Path]:
    """Find Dutch entity subfolders that contain matching `txt` and `ann` data."""

    entity_types = normalize_entity_types(entity_types)
    directories = sorted(path for path in data_root.iterdir() if path.is_dir())
    if not directories:
        raise FileNotFoundError(f"No label directories found under {data_root}")
    selected_directories = [
        directory for directory in directories if any(directory.name.endswith(f"-{entity_type}") for entity_type in entity_types)
    ]
    if not selected_directories:
        raise FileNotFoundError(
            f"No matching label directories found under {data_root} for entity types: {', '.join(entity_types)}"
        )
    for directory in selected_directories:
        if not (directory / "txt").exists() or not (directory / "ann").exists():
            raise FileNotFoundError(f"Expected 'txt' and 'ann' folders under {directory}")
    return selected_directories


def parse_ann_file(ann_path: Path) -> list[Entity]:
    """Parse a BRAT `.ann` file into sorted `Entity` objects."""

    entities: list[Entity] = []
    for raw_line in ann_path.read_text(encoding="utf-8").splitlines():
        if not raw_line or not raw_line.startswith("T"):
            continue
        match = ENTITY_LINE_PATTERN.match(raw_line)
        if match is None:
            raise ValueError(f"Unsupported BRAT entity line in {ann_path}: {raw_line}")
        _, label, start, end, text = match.groups()
        entities.append(Entity(label=label, start=int(start), end=int(end), text=text))
    entities.sort(key=lambda entity: (entity.start, entity.end))
    return entities


def tokenize_with_offsets(text: str) -> tuple[list[str], list[tuple[int, int]]]:
    """Split text into simple tokens and keep each token's character offsets."""

    tokens: list[str] = []
    offsets: list[tuple[int, int]] = []
    for match in WORD_PATTERN.finditer(text):
        tokens.append(match.group(0))
        offsets.append(match.span())
    return tokens, offsets


def spans_overlap(span_a: tuple[int, int], span_b: tuple[int, int]) -> bool:
    """Return whether two half-open character spans overlap."""

    return span_a[0] < span_b[1] and span_b[0] < span_a[1]


def align_entities_to_tokens(offsets: list[tuple[int, int]], entities: list[Entity]) -> list[str]:
    """Convert character-level entity spans into word-level BIO tags."""

    tags = ["O"] * len(offsets)
    for entity in entities:
        entity_span = (entity.start, entity.end)
        matching_token_indices = [
            index for index, token_span in enumerate(offsets) if spans_overlap(token_span, entity_span)
        ]
        if not matching_token_indices:
            continue
        for position, token_index in enumerate(matching_token_indices):
            # BIO format marks the first token as B-LABEL and remaining tokens
            # in the same entity as I-LABEL.
            prefix = "B" if position == 0 else "I"
            proposed_tag = f"{prefix}-{entity.label}"
            if tags[token_index] != "O" and tags[token_index] != proposed_tag:
                raise ValueError(
                    "Overlapping entities are not supported. "
                    f"Conflict in span {entity} at token index {token_index}."
                )
            tags[token_index] = proposed_tag
    return tags


def resolve_overlapping_entities(entities: list[Entity]) -> tuple[list[Entity], int]:
    """Drop overlapping entities (keeping the largest)because one BIO tag cannot represent two spans."""

    selected: list[Entity] = []
    dropped = 0
    for entity in sorted(entities, key=lambda item: (-(item.end - item.start), item.start, item.end)):
        if any(spans_overlap((entity.start, entity.end), (chosen.start, chosen.end)) for chosen in selected):
            dropped += 1
            continue
        selected.append(entity)
    selected.sort(key=lambda entity: (entity.start, entity.end))
    return selected, dropped


def extract_group_id(path_stem: str) -> str:
    """Extract the trailing numeric note id from a dataset filename stem."""

    match = GROUP_ID_PATTERN.search(path_stem)
    if match is None:
        raise ValueError(f"Could not extract numeric group id from '{path_stem}'")
    return match.group(1)


def load_examples(data_root: Path, entity_types: list[str]) -> list[DocumentExample]:
    """Load `.txt`/`.ann` pairs and prepare model-ready document examples."""

    # Accept user-facing names such as "treatment" and convert them to the
    # actual dataset folder names, such as "procedure".
    entity_types = normalize_entity_types(entity_types)

    # This will collect one prepared DocumentExample for each .txt/.ann pair.
    examples: list[DocumentExample] = []

    # Find the requested entity folders, for example the disease, symptom, or
    # procedure folders under the Dutch training-data root.
    for label_directory in find_label_directories(data_root, entity_types):
        # Each label folder is expected to contain raw notes in txt/ and BRAT
        # annotations in ann/.
        txt_dir = label_directory / "txt"
        ann_dir = label_directory / "ann"

        # Process every text note in a stable order so repeated runs behave the
        # same way.
        for txt_path in sorted(txt_dir.glob("*.txt")):
            # The matching annotation file has the same filename stem, but the
            # extension changes from .txt to .ann.
            ann_path = ann_dir / f"{txt_path.stem}.ann"
            if not ann_path.exists():
                raise FileNotFoundError(f"Missing annotation file for {txt_path}")

            # Read the raw clinical note text.
            text = txt_path.read_text(encoding="utf-8")

            # Parse BRAT annotations into Entity objects, then drop overlapping
            # spans that cannot be represented with one BIO tag per token.
            entities, dropped_overlaps = resolve_overlapping_entities(parse_ann_file(ann_path))

            # Split text into simple word/punctuation tokens and keep each
            # token's original character offsets.
            tokens, offsets = tokenize_with_offsets(text)

            # Convert character-level entity spans into word-level BIO labels.
            tags = align_entities_to_tokens(offsets, entities)

            # Store all paths, ids, tokens, labels, and overlap bookkeeping for
            # this single document.
            examples.append(
                DocumentExample(
                    doc_id=txt_path.stem,
                    group_id=extract_group_id(txt_path.stem),
                    source_dir=label_directory.name,
                    text_path=txt_path,
                    ann_path=ann_path,
                    tokens=tokens,
                    tags=tags,
                    dropped_overlaps=dropped_overlaps,
                )
            )

    # If no examples were found, the caller probably passed the wrong root path
    # or requested entity types that do not exist in this dataset.
    if not examples:
        raise RuntimeError(f"No .txt/.ann pairs found under {data_root}")

    return examples


def grouped_split(
    examples: list[DocumentExample],
    validation_ratio: float,
    test_ratio: float,
    seed: int,
) -> dict[str, list[DocumentExample]]:
    """Split examples into train, test, and validation data by note group so related label variants do not leak."""

    if validation_ratio < 0 or test_ratio < 0 or validation_ratio + test_ratio >= 1:
        raise ValueError("validation_ratio and test_ratio must be >= 0 and sum to less than 1.")

    groups: dict[str, list[DocumentExample]] = defaultdict(list)
    for example in examples:
        groups[example.group_id].append(example)

    group_ids = list(groups)
    rng = random.Random(seed)
    rng.shuffle(group_ids)

    total_groups = len(group_ids)
    test_count = max(1, round(total_groups * test_ratio)) if test_ratio > 0 else 0
    validation_count = max(1, round(total_groups * validation_ratio)) if validation_ratio > 0 else 0
    if test_count + validation_count >= total_groups:
        raise ValueError("The chosen split ratios leave no groups for training.")

    test_ids = set(group_ids[:test_count])
    validation_ids = set(group_ids[test_count : test_count + validation_count])

    split_examples = {"train": [], "validation": [], "test": []}
    for group_id, group_examples in groups.items():
        if group_id in test_ids:
            split_examples["test"].extend(group_examples)
        elif group_id in validation_ids:
            split_examples["validation"].extend(group_examples)
        else:
            split_examples["train"].extend(group_examples)
    return split_examples


def subsample_training_groups(
    split_examples: dict[str, list[DocumentExample]],
    train_fraction: float,
    seed: int,
) -> dict[str, list[DocumentExample]]:
    """Keep a deterministic fraction of train groups while leaving validation/test untouched."""

    if not 0 < train_fraction <= 1:
        raise ValueError("--train-fraction must be greater than 0 and less than or equal to 1.")
    if train_fraction == 1:
        return split_examples

    train_groups: dict[str, list[DocumentExample]] = defaultdict(list)
    for example in split_examples["train"]:
        train_groups[example.group_id].append(example)

    group_ids = sorted(train_groups)
    rng = random.Random(seed)
    rng.shuffle(group_ids)

    kept_group_count = max(1, round(len(group_ids) * train_fraction))
    kept_group_ids = set(group_ids[:kept_group_count])

    return {
        "train": [
            example
            for group_id in group_ids
            if group_id in kept_group_ids
            for example in train_groups[group_id]
        ],
        "validation": split_examples["validation"],
        "test": split_examples["test"],
    }


def tokenizer_length(tokenizer: Any, tokens: list[str]) -> int:
    """Return the number of model subtokens, including special tokens."""

    return len(tokenizer(tokens, is_split_into_words=True, truncation=False)["input_ids"])


def sentence_spans(tokens: list[str]) -> list[tuple[int, int]]:
    """Split word/punctuation tokens into simple sentence spans."""

    spans: list[tuple[int, int]] = []
    start = 0
    for index, token in enumerate(tokens):
        if token in {".", "!", "?"}:
            spans.append((start, index + 1))
            start = index + 1
    if start < len(tokens):
        spans.append((start, len(tokens)))
    return [(start, end) for start, end in spans if start < end]


def normalize_chunk_tags(tags: list[str]) -> list[str]:
    """Make a chunk-initial I- tag legal BIO by converting it to B-."""

    if tags and tags[0].startswith("I-"):
        return ["B-" + tags[0][2:], *tags[1:]]
    return tags


def split_long_sentence(
    example: DocumentExample,
    start: int,
    end: int,
    tokenizer: Any,
    max_length: int,
    first_chunk_index: int,
    include_dropped_overlaps: bool,
) -> list[DocumentExample]:
    """Split one overlong sentence into token chunks that fit max_length."""

    chunks: list[DocumentExample] = []
    chunk_index = first_chunk_index
    cursor = start
    while cursor < end:
        best_end = cursor + 1
        for candidate_end in range(cursor + 1, end + 1):
            if tokenizer_length(tokenizer, example.tokens[cursor:candidate_end]) <= max_length:
                best_end = candidate_end
            else:
                break
        chunk_tags = normalize_chunk_tags(example.tags[cursor:best_end])
        chunks.append(
            DocumentExample(
                doc_id=f"{example.doc_id}::chunk{chunk_index:03d}",
                group_id=example.group_id,
                source_dir=example.source_dir,
                text_path=example.text_path,
                ann_path=example.ann_path,
                tokens=example.tokens[cursor:best_end],
                tags=chunk_tags,
                dropped_overlaps=example.dropped_overlaps if include_dropped_overlaps and chunk_index == first_chunk_index else 0,
            )
        )
        chunk_index += 1
        cursor = best_end
    return chunks


def sentence_chunk_example(example: DocumentExample, tokenizer: Any, max_length: int) -> list[DocumentExample]:
    """Split one document into sentence-boundary chunks that fit max_length."""

    if tokenizer_length(tokenizer, example.tokens) <= max_length:
        return [example]

    chunks: list[DocumentExample] = []
    current_start: int | None = None
    current_end: int | None = None

    def flush() -> None:
        nonlocal current_start, current_end
        if current_start is None or current_end is None:
            return
        chunk_tags = normalize_chunk_tags(example.tags[current_start:current_end])
        chunks.append(
            DocumentExample(
                doc_id=f"{example.doc_id}::chunk{len(chunks):03d}",
                group_id=example.group_id,
                source_dir=example.source_dir,
                text_path=example.text_path,
                ann_path=example.ann_path,
                tokens=example.tokens[current_start:current_end],
                tags=chunk_tags,
                dropped_overlaps=example.dropped_overlaps if not chunks else 0,
            )
        )
        current_start = None
        current_end = None

    for sentence_start, sentence_end in sentence_spans(example.tokens):
        sentence_tokens = example.tokens[sentence_start:sentence_end]
        if tokenizer_length(tokenizer, sentence_tokens) > max_length:
            flush()
            chunks.extend(
                split_long_sentence(
                    example=example,
                    start=sentence_start,
                    end=sentence_end,
                    tokenizer=tokenizer,
                    max_length=max_length,
                    first_chunk_index=len(chunks),
                    include_dropped_overlaps=not chunks,
                )
            )
            continue

        if current_start is None:
            current_start = sentence_start
            current_end = sentence_end
            continue

        candidate_tokens = example.tokens[current_start:sentence_end]
        if tokenizer_length(tokenizer, candidate_tokens) <= max_length:
            current_end = sentence_end
        else:
            flush()
            current_start = sentence_start
            current_end = sentence_end

    flush()
    return chunks


def apply_chunking(
    split_examples: dict[str, list[DocumentExample]],
    chunking: str,
    tokenizer: Any,
    max_length: int,
) -> dict[str, list[DocumentExample]]:
    """Apply the requested document chunking strategy to every split."""

    if chunking == "none":
        return split_examples
    if chunking != "sentence":
        raise ValueError(f"Unsupported chunking strategy: {chunking}")
    return {
        split_name: [
            chunk
            for example in examples
            for chunk in sentence_chunk_example(example, tokenizer, max_length)
        ]
        for split_name, examples in split_examples.items()
    }


def build_label_list(examples: Iterable[DocumentExample]) -> list[str]:
    """Build the ordered model label vocabulary from the examples' BIO tags."""

    entity_types = sorted(
        {
            tag.split("-", 1)[1]
            for example in examples
            for tag in example.tags
            if tag != "O"
        }
    )
    labels = ["O"]
    for entity_type in entity_types:
        labels.append(f"B-{entity_type}")
        labels.append(f"I-{entity_type}")
    return labels


def build_hf_datasets(split_examples: dict[str, list[DocumentExample]]) -> DatasetDict:
    """Convert Python examples into a Hugging Face `DatasetDict`."""

    from datasets import Dataset, DatasetDict

    features = ["doc_id", "group_id", "source_dir", "tokens", "ner_tags"]
    return DatasetDict(
        {
            split_name: Dataset.from_list(
                [
                    {
                        "doc_id": example.doc_id,
                        "group_id": example.group_id,
                        "source_dir": example.source_dir,
                        "tokens": example.tokens,
                        "ner_tags": example.tags,
                    }
                    for example in examples
                ]
            )
            if examples
            else Dataset.from_dict({feature: [] for feature in features})
            for split_name, examples in split_examples.items()
        }
    )


def tokenize_and_align_labels(batch, tokenizer, label_to_id, max_length: int):
    """Tokenize words into model subwords and align BIO labels to those subwords."""

    tokenized = tokenizer(
        batch["tokens"],
        is_split_into_words=True,
        truncation=True,
        max_length=max_length,
    )

    aligned_labels = []
    first_subtoken_mask = []
    for batch_index, tags in enumerate(batch["ner_tags"]):
        word_ids = tokenized.word_ids(batch_index=batch_index)
        previous_word_id = None
        label_ids = []
        word_start_mask = []
        for word_id in word_ids:
            if word_id is None:
                # Special tokens such as <s>, </s>, [CLS], or padding should
                # not contribute to the token-classification loss.
                label_ids.append(-100)
                word_start_mask.append(0)
            elif word_id != previous_word_id:
                # First subtoken of a word keeps the original word-level label.
                label_ids.append(label_to_id[tags[word_id]])
                word_start_mask.append(1)
            else:
                # Later subtokens continue the same entity. A B- tag becomes
                # I- so the model does not see every subtoken as a new entity.
                current_label = tags[word_id]
                if current_label.startswith("B-"):
                    current_label = "I-" + current_label[2:]
                label_ids.append(label_to_id[current_label])
                word_start_mask.append(0)
            previous_word_id = word_id
        aligned_labels.append(label_ids)
        first_subtoken_mask.append(word_start_mask)
    tokenized["labels"] = aligned_labels
    tokenized["first_subtoken_mask"] = first_subtoken_mask
    return tokenized


def decode_word_tags_from_subtoken_logits(logits: Any, word_ids: list[int | None], id_to_label: dict[int, str]) -> list[str]:
    """Average subtoken logits and return one predicted BIO tag per word."""

    # Hugging Face returns logits with shape: batch x subtokens x labels. These
    # inference paths process one example at a time, so remove the batch axis.
    subtoken_logits = logits.squeeze(0)

    word_order: list[int] = []
    word_to_token_indices: dict[int, list[int]] = {}
    for token_index, word_id in enumerate(word_ids):
        if word_id is None:
            continue
        if word_id not in word_to_token_indices:
            word_order.append(word_id)
            word_to_token_indices[word_id] = []
        word_to_token_indices[word_id].append(token_index)

    predicted_tags: list[str] = []
    for word_id in word_order:
        token_indices = word_to_token_indices[word_id]
        averaged_logits = subtoken_logits[token_indices].mean(dim=0)
        predicted_id = int(averaged_logits.argmax(dim=-1).item())
        predicted_tags.append(id_to_label[predicted_id])
    return predicted_tags


def compute_metrics_factory(id_to_label):
    """Create a seqeval metrics function for Hugging Face `Trainer`."""

    from seqeval.metrics import f1_score, precision_score, recall_score
    import numpy as np

    def compute_metrics(eval_prediction):
        """Compute entity-level precision, recall, and F1 for one eval pass."""

        logits, labels = eval_prediction
        predictions = np.argmax(logits, axis=-1)

        true_predictions: list[list[str]] = []
        true_labels: list[list[str]] = []
        for prediction_row, label_row in zip(predictions, labels):
            row_predictions: list[str] = []
            row_labels: list[str] = []
            for predicted_id, label_id in zip(prediction_row, label_row):
                if label_id == -100:
                    continue
                row_predictions.append(id_to_label[int(predicted_id)])
                row_labels.append(id_to_label[int(label_id)])
            true_predictions.append(row_predictions)
            true_labels.append(row_labels)

        return {
            "precision": precision_score(true_labels, true_predictions),
            "recall": recall_score(true_labels, true_predictions),
            "f1": f1_score(true_labels, true_predictions),
        }

    return compute_metrics


def write_dataset_summary(
    output_dir: Path,
    split_examples: dict[str, list[DocumentExample]],
    labels: list[str],
    train_fraction: float,
    chunking: str,
    max_length: int,
) -> None:
    """Write split sizes, label names, and entity counts to JSON."""

    summary = {
        "labels": labels,
        "train_fraction": train_fraction,
        "chunking": chunking,
        "max_length": max_length,
        "splits": {},
    }
    for split_name, examples in split_examples.items():
        tag_counter = Counter(
            tag.split("-", 1)[1]
            for example in examples
            for tag in example.tags
            if tag.startswith("B-")
        )
        summary["splits"][split_name] = {
            "documents": len(examples),
            "groups": len({example.group_id for example in examples}),
            "entity_counts": dict(sorted(tag_counter.items())),
            "dropped_overlapping_entities": sum(example.dropped_overlaps for example in examples),
        }
    (output_dir / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


def write_predictions(
    output_dir: Path,
    trainer: Any,
    tokenized_test_dataset: Any,
    id_to_label: dict[int, str],
) -> None:
    """Write token-level gold and predicted tags for the test split."""

    import numpy as np

    predictions, labels, _ = trainer.predict(tokenized_test_dataset)
    prediction_ids = np.argmax(predictions, axis=-1)
    rows = []
    for example, prediction_row, label_row in zip(tokenized_test_dataset, prediction_ids, labels):
        predicted_tags: list[str] = []
        gold_tags: list[str] = []
        for predicted_id, label_id, first_subtoken in zip(
            prediction_row,
            label_row,
            example["first_subtoken_mask"],
        ):
            if label_id == -100 or first_subtoken != 1:
                continue
            predicted_tags.append(id_to_label[int(predicted_id)])
            gold_tags.append(id_to_label[int(label_id)])
        rows.append(
            {
                "doc_id": example["doc_id"],
                "group_id": example["group_id"],
                "tokens": example["tokens"][: len(gold_tags)],
                "gold_tags": gold_tags,
                "predicted_tags": predicted_tags,
            }
        )
    (output_dir / "test_predictions.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")


def has_examples(dataset: Any) -> bool:
    """Return whether a Hugging Face dataset split contains any rows."""

    return len(dataset) > 0


def entity_types_for_report(entity_types: list[str]) -> str:
    """Return normalized entity types as a stable report string."""

    return "+".join(normalize_entity_types(entity_types))


def append_metrics_csv(
    csv_path: Path,
    args: argparse.Namespace,
    split_examples: dict[str, list[DocumentExample]],
    eval_metrics: dict[str, float] | None,
    test_metrics: dict[str, float] | None,
) -> None:
    """Append one run-level metric row to a CSV file."""

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "model_name",
        "entity_types",
        "output_dir",
        "seed",
        "train_fraction",
        "validation_ratio",
        "test_ratio",
        "max_length",
        "chunking",
        "learning_rate",
        "train_batch_size",
        "eval_batch_size",
        "num_train_epochs",
        "train_documents",
        "train_groups",
        "validation_documents",
        "validation_groups",
        "test_documents",
        "test_groups",
        "eval_precision",
        "eval_recall",
        "eval_f1",
        "eval_loss",
        "test_precision",
        "test_recall",
        "test_f1",
        "test_loss",
    ]

    def metric(metrics: dict[str, float] | None, name: str) -> float | str:
        if metrics is None:
            return ""
        return metrics.get(name, "")

    row = {
        "model_name": args.model_name,
        "entity_types": entity_types_for_report(args.entity_types),
        "output_dir": str(args.output_dir),
        "seed": args.seed,
        "train_fraction": args.train_fraction,
        "validation_ratio": args.validation_ratio,
        "test_ratio": args.test_ratio,
        "max_length": args.max_length,
        "chunking": args.chunking,
        "learning_rate": args.learning_rate,
        "train_batch_size": args.train_batch_size,
        "eval_batch_size": args.eval_batch_size,
        "num_train_epochs": args.num_train_epochs,
        "train_documents": len(split_examples["train"]),
        "train_groups": len({example.group_id for example in split_examples["train"]}),
        "validation_documents": len(split_examples["validation"]),
        "validation_groups": len({example.group_id for example in split_examples["validation"]}),
        "test_documents": len(split_examples["test"]),
        "test_groups": len({example.group_id for example in split_examples["test"]}),
        "eval_precision": metric(eval_metrics, "eval_precision"),
        "eval_recall": metric(eval_metrics, "eval_recall"),
        "eval_f1": metric(eval_metrics, "eval_f1"),
        "eval_loss": metric(eval_metrics, "eval_loss"),
        "test_precision": metric(test_metrics, "test_precision"),
        "test_recall": metric(test_metrics, "test_recall"),
        "test_f1": metric(test_metrics, "test_f1"),
        "test_loss": metric(test_metrics, "test_loss"),
    }

    write_header = not csv_path.exists() or csv_path.stat().st_size == 0
    with csv_path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def main() -> None:
    """Run the full training workflow from raw annotations to saved model."""

    import numpy as np
    from seqeval.metrics import classification_report
    from transformers import (
        AutoModelForTokenClassification,
        AutoTokenizer,
        DataCollatorForTokenClassification,
        Trainer,
        TrainingArguments,
        set_seed,
    )

    args = parse_args()
    set_seed(args.seed)

    examples = load_examples(args.data_root, args.entity_types)
    split_examples = grouped_split(
        examples=examples,
        validation_ratio=args.validation_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
    )
    split_examples = subsample_training_groups(
        split_examples=split_examples,
        train_fraction=args.train_fraction,
        seed=args.seed,
    )
    labels = build_label_list(examples)
    label_to_id = {label: index for index, label in enumerate(labels)}
    id_to_label = {index: label for label, index in label_to_id.items()}

    tokenizer_kwargs = {"trust_remote_code": args.trust_remote_code}
    if not args.no_add_prefix_space:
        tokenizer_kwargs["add_prefix_space"] = True
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, **tokenizer_kwargs)
    split_examples = apply_chunking(
        split_examples=split_examples,
        chunking=args.chunking,
        tokenizer=tokenizer,
        max_length=args.max_length,
    )

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    write_dataset_summary(output_dir, split_examples, labels, args.train_fraction, args.chunking, args.max_length)

    raw_datasets = build_hf_datasets(split_examples)
    tokenized_datasets = raw_datasets.map(
        lambda batch: tokenize_and_align_labels(batch, tokenizer, label_to_id, args.max_length),
        batched=True,
        desc="Tokenizing and aligning labels",
    )

    # The base encoder gains a token-classification head with one output per
    # BIO label. Hugging Face stores id2label/label2id in the saved config.
    model = AutoModelForTokenClassification.from_pretrained(
        args.model_name,
        num_labels=len(labels),
        id2label=id_to_label,
        label2id=label_to_id,
        trust_remote_code=args.trust_remote_code,
    )

    load_best_model_at_end = args.eval_strategy != "no" and args.save_strategy != "no"
    if load_best_model_at_end and args.eval_strategy != args.save_strategy:
        raise ValueError(
            "--eval-strategy and --save-strategy must match when load_best_model_at_end is enabled."
        )

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.train_batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        num_train_epochs=args.num_train_epochs,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        logging_steps=args.logging_steps,
        eval_strategy=args.eval_strategy,
        save_strategy=args.save_strategy,
        save_total_limit=args.save_total_limit,
        load_best_model_at_end=load_best_model_at_end,
        metric_for_best_model="f1",
        greater_is_better=True,
        report_to=args.report_to if args.report_to != "none" else [],
        fp16=args.fp16,
        bf16=args.bf16,
    )

    # Trainer owns the training loop, batching, evaluation, checkpointing, and
    # metric calls. The data collator pads token/label sequences per batch.
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_datasets["train"],
        eval_dataset=tokenized_datasets["validation"],
        processing_class=tokenizer,
        data_collator=DataCollatorForTokenClassification(tokenizer=tokenizer),
        compute_metrics=compute_metrics_factory(id_to_label),
    )

    trainer.train()
    trainer.save_model()
    tokenizer.save_pretrained(output_dir)

    eval_metrics = None
    if has_examples(tokenized_datasets["validation"]):
        eval_metrics = trainer.evaluate(tokenized_datasets["validation"], metric_key_prefix="eval")

    test_metrics = None
    if has_examples(tokenized_datasets["test"]):
        test_metrics = trainer.evaluate(tokenized_datasets["test"], metric_key_prefix="test")
        print("Test metrics:")
        print(json.dumps(test_metrics, indent=2))

        predictions, labels_array, _ = trainer.predict(tokenized_datasets["test"])
        prediction_ids = np.argmax(predictions, axis=-1)
        filtered_predictions: list[list[str]] = []
        filtered_labels: list[list[str]] = []
        for prediction_row, label_row in zip(prediction_ids, labels_array):
            prediction_tags: list[str] = []
            gold_tags: list[str] = []
            for predicted_id, label_id in zip(prediction_row, label_row):
                if label_id == -100:
                    continue
                prediction_tags.append(id_to_label[int(predicted_id)])
                gold_tags.append(id_to_label[int(label_id)])
            filtered_predictions.append(prediction_tags)
            filtered_labels.append(gold_tags)
        (output_dir / "test_classification_report.txt").write_text(
            classification_report(filtered_labels, filtered_predictions, digits=4),
            encoding="utf-8",
        )

        if args.save_predictions:
            write_predictions(
                output_dir=output_dir,
                trainer=trainer,
                tokenized_test_dataset=tokenized_datasets["test"],
                id_to_label=id_to_label,
            )

    if args.metrics_csv is not None:
        append_metrics_csv(
            csv_path=args.metrics_csv,
            args=args,
            split_examples=split_examples,
            eval_metrics=eval_metrics,
            test_metrics=test_metrics,
        )


if __name__ == "__main__":
    main()
