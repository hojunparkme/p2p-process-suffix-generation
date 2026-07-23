# TPGLR: Transition Probability-Guided LLM Reasoning

**Zero-shot process suffix generation using business-context queries and community-specific transition probabilities.**

**Ho Jun Park** · Industrial and Information Systems Engineering, Soongsil University

[![License](https://img.shields.io/badge/license-MIT-yellow.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![Dataset](https://img.shields.io/badge/dataset-BPI%20Challenge%202019-green.svg)](https://doi.org/10.4121/uuid:d06aff4b-79f0-45e6-8ec8-e19730c248f1)

---

![TPGLR framework](assets/framework.png)

## Overview

Predictive process monitoring commonly generates the remaining activity sequence from an observed prefix. Prefix-only models, however, cannot distinguish cases that share the same recorded history but differ in the underlying business situation.

TPGLR addresses this limitation by combining two information sources:

1. a **natural-language query** describing the current business issue, and
2. a **community-specific candidate list** derived from historical transition probabilities.

At each generation step, an LLM selects one next activity from the filtered candidates and repeats the process until `<END>` is selected. The suffix-generation component requires **no task-specific model training or fine-tuning** and no per-process narrative template.

## Pipeline

### Offline preparation used in the study

- Represent process cases as direction-aware graph embeddings
- Group behaviorally similar cases with Leiden community detection
- Compute community-specific transition probabilities
- For a new case, combine prefix-based fitness scores with the business-context query to select a community

### Iterative inference

- Retrieve plausible next activities from the selected community
- Build a prompt using the query, prefix, generated suffix, and candidate list
- Ask the LLM to select one next activity
- Append the activity and repeat until `<END>` or the maximum step count

> **Repository scope:** To keep this portfolio repository lightweight, the released inference script uses the community assignments and transition tables precomputed during the study. It focuses on the candidate-guided generation logic, the controlled LLM-only ablation, archived predictions, and evaluation.

## Key results

### Overall performance

Thesis-reported results on 180 exception-handling instances from the BPI Challenge 2019 Purchase-to-Pay process:

| Method | F1 score | DL similarity |
| --- | ---: | ---: |
| SuTraN | 0.529 | 0.403 |
| Tax LSTM | 0.634 | 0.507 |
| LLM-only | 0.786 | 0.663 |
| **TPGLR** | **0.839** | **0.726** |

TPGLR improves over LLM-only by **5.3 percentage points in F1** and **6.3 points in Damerau-Levenshtein similarity**, isolating the contribution of transition-probability candidate filtering beyond the business-context query.

### Category-level performance

Each cell reports **F1 / DL similarity**. TPGLR achieves the highest performance in all six exception-handling categories.

| Event category | SuTraN | Tax LSTM | LLM-only | TPGLR |
| --- | ---: | ---: | ---: | ---: |
| Cancel invoice receipt | 0.528 / 0.391 | 0.669 / 0.606 | 0.717 / 0.553 | **0.762 / 0.628** |
| Change delivery indicator | 0.461 / 0.368 | 0.553 / 0.461 | 0.661 / 0.530 | **0.761 / 0.604** |
| Change price | 0.604 / 0.425 | 0.699 / 0.551 | 0.752 / 0.637 | **0.838 / 0.739** |
| Change quantity | 0.497 / 0.384 | 0.617 / 0.484 | 0.776 / 0.638 | **0.802 / 0.676** |
| Remove payment block | 0.541 / 0.421 | 0.696 / 0.590 | 0.906 / 0.817 | **0.948 / 0.873** |
| Vendor creates debit memo | 0.598 / 0.465 | 0.545 / 0.330 | 0.837 / 0.733 | **0.914 / 0.832** |

### Exact sequence quality

| Method | Perfect match | Perfect recall |
| --- | ---: | ---: |
| SuTraN | 11 / 180 (6.1%) | 35 / 180 (19.4%) |
| Tax LSTM | 30 / 180 (16.7%) | 52 / 180 (28.9%) |
| LLM-only | 52 / 180 (28.9%) | 113 / 180 (62.8%) |
| **TPGLR** | **75 / 180 (41.7%)** | **118 / 180 (65.6%)** |

The largest remaining error source is over-generation near process termination: many non-exact predictions contain the correct activities in the correct order but append unnecessary closing activities.

## My contributions

- Designed the TPGLR framework combining business-context queries with transition-probability guidance
- Integrated process case communities with iterative candidate filtering
- Designed the prompts for context-aware next-activity reasoning and termination checks
- Constructed and reviewed the 180-instance exception-handling evaluation set
- Implemented TPGLR, the LLM-only ablation, evaluation metrics, and baseline experiments
- Analyzed overall, category-level, exact-match, and termination-error results

## Quick start

### 1. Install the core dependencies

```bash
pip install -r requirements.txt
```

### 2. Recompute metrics from the archived predictions

No API key or original XES file is required for this step.

```bash
python src/evaluate/compute_metrics.py
```

This prints overall F1 and DL similarity, category-level results, perfect match, and perfect recall for all four methods. To regenerate the human-readable prediction table, run `python src/evaluate/export_archived_results.py`.

### 3. Run a small TPGLR demonstration

Copy the environment template and add an Anthropic API key:

```bash
cp .env.example .env
```

Then run a few released evaluation instances:

```bash
python src/experiment/run_generation.py --method tpglr --limit 3
```

Run the controlled LLM-only ablation with the same query, prefix, prompt, parsing, and stopping logic:

```bash
python src/experiment/run_generation.py --method llm-only --limit 3
```

New runs are saved as `results/tpglr_rerun.pkl` or `results/llm-only_rerun.pkl`. Each record includes the generated suffix and a step-by-step candidate trace.

## Data and artifacts

The repository includes:

- `data/qa_dataset_final.pkl`: 180 evaluation instances with prefix, query, target suffix, and precomputed community assignment
- `data/transitions/`: six community-specific transition-probability tables
- `results/`: archived per-instance predictions for TPGLR, LLM-only, Tax LSTM, and SuTraN
- `results/archived_predictions.csv`: human-readable export of all 720 method-instance predictions
- `models/`: the archived Tax LSTM checkpoint and metadata

The original BPI Challenge 2019 XES file is not included. It is only required to retrain the supervised baseline:

```text
data/BPI_Challenge_2019.xes
```

See [DATA_LICENSE.md](DATA_LICENSE.md) for dataset attribution and derivative-artifact notes.

## Optional baseline reruns

### Tax LSTM

Install the additional dependencies and download the BPI Challenge 2019 XES file:

```bash
pip install -r requirements-baselines.txt
python src/baselines/tax_lstm_torch.py \
  --xes data/BPI_Challenge_2019.xes \
  --qa data/qa_dataset_final.pkl \
  --output outputs/tax_lstm
```

### SuTraN

SuTraN requires its official repository and trained artifacts. Set `SUTRAN_DIR` to the cloned repository before running:

```bash
export SUTRAN_DIR=/path/to/SuffixTransformerNetwork
python src/baselines/sutran_qa_eval.py
```

These scripts are included as experiment references; the archived baseline predictions in `results/` are sufficient to inspect and recompute the reported comparison.

## Repository structure

```text
assets/                 framework figure
data/                   evaluation instances and transition tables
models/                 archived Tax LSTM checkpoint and metadata
results/                archived predictions and rerun outputs
src/experiment/         TPGLR and LLM-only generation
src/evaluate/           shared evaluation metrics
src/baselines/          Tax LSTM and SuTraN experiment scripts
```

## Reproduction notes

- The released generation demo uses the community assignments precomputed during the study. The thesis method selected communities using prefix-based fitness and the business-context query.
- LLM outputs can vary across API versions even with temperature set to zero.
- The archived LLM-only run contains one transient API failure. Therefore, recomputing metrics from the included archive yields DL similarity `0.661`, whereas the completed run reported in the thesis yielded `0.663`.
- All methods are evaluated with the same multiset F1 and length-normalized Damerau-Levenshtein similarity implementation.

## Citation

```bibtex
@mastersthesis{park2026tpglr,
  title  = {Transition Probability-Guided LLM Reasoning for Zero-Shot Process Suffix Generation},
  author = {Park, Ho Jun},
  school = {Soongsil University},
  year   = {2026}
}
```

## License

The source code is released under the [MIT License](LICENSE). Dataset-derived artifacts retain the attribution requirements of the BPI Challenge 2019 dataset; see [DATA_LICENSE.md](DATA_LICENSE.md).
