# Dutch Clinical NER Fine-Tuning

This workspace now includes a training script that fine-tunes a Dutch RoBERTa-style model such as `CLTL/MedRoBERTa.nl` on the BRAT-formatted Dutch clinical NER data in this folder.

## What the script does

- Reads `.txt` and `.ann` pairs directly from the Dutch `MultiClinNER-nl` folders.
- Can train on all entity folders together or on a single subset such as `disease`.
- Supports `treatment` as a command-line alias for the `procedure` subset.
- Converts BRAT entity spans into BIO tags.
- Keeps note variants with the same numeric note ID in the same split to reduce train/test leakage.
- Fine-tunes a Hugging Face token classification model and writes evaluation artifacts to `outputs/`.

## Install

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Train

```bash
python3 train_medroberta_dutch_ner.py \
  --data-root MultiClinAI-training+NER_test_bg_v1.2.1_260320/MultiClinNER/MultiClinNER-nl/MultiClinNER-nl-train \
  --model-name CLTL/MedRoBERTa.nl \
  --output-dir outputs/medroberta-nl-clinical-ner \
  --num-train-epochs 5 \
  --train-batch-size 8 \
  --eval-batch-size 8 \
  --learning-rate 3e-5 \
  --save-predictions
```

## Train Only Disease

```bash
python3 train_medroberta_dutch_ner.py \
  --data-root MultiClinAI-training+NER_test_bg_v1.2.1_260320/MultiClinNER/MultiClinNER-nl/MultiClinNER-nl-train \
  --entity-types disease \
  --model-name CLTL/MedRoBERTa.nl \
  --output-dir outputs/medroberta-nl-disease-only \
  --validation-ratio 0.15 \
  --test-ratio 0 \
  --num-train-epochs 5 \
  --train-batch-size 8 \
  --eval-batch-size 8 \
  --learning-rate 3e-5
```

## Train Only Symptoms

```bash
python3 train_medroberta_dutch_ner.py \
  --data-root MultiClinAI-training+NER_test_bg_v1.2.1_260320/MultiClinNER/MultiClinNER-nl/MultiClinNER-nl-train \
  --entity-types symptom \
  --model-name CLTL/MedRoBERTa.nl \
  --output-dir outputs/medroberta-nl-symptom-only \
  --validation-ratio 0.15 \
  --test-ratio 0 \
  --num-train-epochs 5 \
  --train-batch-size 8 \
  --eval-batch-size 8 \
  --learning-rate 3e-5
```

## Train Only Treatment

```bash
python3 train_medroberta_dutch_ner.py \
  --data-root MultiClinAI-training+NER_test_bg_v1.2.1_260320/MultiClinNER/MultiClinNER-nl/MultiClinNER-nl-train \
  --entity-types treatment \
  --model-name CLTL/MedRoBERTa.nl \
  --output-dir outputs/medroberta-nl-treatment-only \
  --validation-ratio 0.15 \
  --test-ratio 0 \
  --num-train-epochs 5 \
  --train-batch-size 8 \
  --eval-batch-size 8 \
  --learning-rate 3e-5
```

## Show Example Predictions

```bash
python3 show_model_examples.py
```

This recreates the validation split and prints 3 correct plus 3 incorrect examples for each saved model:

- complete
- disease
- symptom
- treatment

## Audit Max Length Truncation

```bash
python3 audit_max_length.py \
  --model-name CLTL/MedRoBERTa.nl \
  --entity-types disease symptom procedure \
  --max-lengths 128 256 384 512 \
  --output-csv outputs/max_length_audit.csv \
  --output-json outputs/max_length_audit.json
```

If the tokenizer is already saved locally, you can avoid a Hugging Face download by pointing `--model-name` at an output directory such as `outputs/medroberta-nl-disease-only`.

## Data Efficiency Runs

Use `--train-fraction` to keep validation and test fixed while training on a smaller fraction of the training groups:

```bash
python3 train_medroberta_dutch_ner.py \
  --data-root MultiClinAI-training+NER_test_bg_v1.2.1_260320/MultiClinNER/MultiClinNER-nl/MultiClinNER-nl-train \
  --entity-types disease \
  --model-name CLTL/MedRoBERTa.nl \
  --output-dir outputs/medroberta-nl-disease-frac-25 \
  --validation-ratio 0.15 \
  --test-ratio 0.15 \
  --train-fraction 0.25 \
  --seed 14 \
  --num-train-epochs 5 \
  --train-batch-size 16 \
  --eval-batch-size 16 \
  --learning-rate 3e-5 \
  --max-length 512
```

For repeated runs, use seeds `14`, `15`, and `16`. Keep the same train/validation/test ratios across all runs.

## Sentence Chunking For Long Notes

Use `--chunking sentence` to split long notes into sentence-boundary chunks before tokenization instead of truncating each note at `--max-length`:

```bash
python3 train_medroberta_dutch_ner.py \
  --data-root MultiClinAI-training+NER_test_bg_v1.2.1_260320/MultiClinNER/MultiClinNER-nl/MultiClinNER-nl-train \
  --entity-types disease \
  --model-name CLTL/MedRoBERTa.nl \
  --output-dir outputs/medroberta-nl-disease-sentence-512 \
  --validation-ratio 0.15 \
  --test-ratio 0.15 \
  --train-fraction 1.0 \
  --seed 14 \
  --num-train-epochs 5 \
  --train-batch-size 16 \
  --eval-batch-size 16 \
  --learning-rate 3e-5 \
  --max-length 512 \
  --chunking sentence \
  --metrics-csv outputs/metrics.csv \
  --save-predictions
```

The split is still done by note group first; chunking happens afterward, so chunks from the same original note cannot leak across train/validation/test.

## BioClinical ModernBERT Full Context

BioClinical ModernBERT supports an 8192-token context window. To run it without sentence chunking, use the dedicated wrapper:

```bash
python3 run_bioclinical_modernbert_full_context.py \
  --entity-types disease \
  --seed 14 \
  --bf16
```

This forwards to `train_medroberta_dutch_ner.py` with:

- `--model-name thomas-sounack/BioClinical-ModernBERT-base`
- `--max-length 8192`
- `--chunking none`
- `--train-batch-size 1`
- `--eval-batch-size 1`
- `--gradient-accumulation-steps 16`

The full 9-run grid for disease, symptom, and treatment across seeds `14`, `15`, and `16` is in `runs/runs_bioclinical_full_context.csv`. On Snellius, submit:

```bash
sbatch slurm/slurm_bioclinical_full_context.sh
```

If the tokenizer rejects `add_prefix_space`, rerun with `--no-add-prefix-space` or set `no_add_prefix_space=true` in the CSV row.

## Run Inference With The 3 Separate Models

```bash
python3 run_clinical_ner.py --text "Patiënt heeft dyspneu, hypertensie en kreeg een Elektrocardiogram."
```

To use newly trained model folders, pass them explicitly:

```bash
python3 run_clinical_ner.py \
  --text "Patiënt heeft dyspneu, hypertensie en kreeg een Elektrocardiogram." \
  --disease-model-dir outputs/final/medroberta/disease/seed_14 \
  --symptom-model-dir outputs/final/medroberta/symptom/seed_14 \
  --treatment-model-dir outputs/final/medroberta/treatment/seed_14
```

Or on a file:

```bash
python3 run_clinical_ner.py --text-file /path/to/note.txt --output-json outputs/note_predictions.json
```

This loads the saved `disease`, `symptom`, and `treatment` models, runs all 3, and merges the predicted spans into one output.

## Outputs

After training, the script writes:

- `dataset_summary.json`
- `test_classification_report.txt`
- `test_predictions.json` if `--save-predictions` is enabled
- one run-level row to `--metrics-csv`, if provided
- the fine-tuned model and tokenizer

## Notes

- The Dutch corpus is distributed across `disease`, `symptom`, and `procedure` folders. The script trains on all of them together.
- Some note texts with the same numeric ID differ slightly across those folders, so the split is grouped by numeric ID to keep related variants together.
- A subset of BRAT files contains overlapping mentions of the same label type. Since standard BIO tagging cannot represent overlaps, the script keeps the longest span in each overlap set and records the number dropped in `dataset_summary.json`.
- The `--model-name` argument is configurable in case you want to try a different Dutch encoder.
