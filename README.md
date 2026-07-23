# TPGLR: Transition Probability-Guided LLM Reasoning

**Zero-shot process suffix generation using business-context queries and community-specific transition probabilities.**

**Ho Jun Park** · Industrial and Information Systems Engineering, Soongsil University

[![License](https://img.shields.io/badge/license-MIT-yellow.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![Dataset](https://img.shields.io/badge/dataset-BPI%20Challenge%202019-green.svg)](https://doi.org/10.4121/uuid:d06aff4b-79f0-45e6-8ec8-e19730c248f1)

---

![TPGLR framework](assets/framework.png)

## Overview

Predictive process monitoring commonly generates the remaining activity sequence from an observed prefix. Prefix-only models cannot distinguish cases that share the same recorded history but differ in the underlying business situation.

TPGLR combines two information sources:

1. a **natural-language query** describing the current business issue, and
2. a **community-specific candidate list** derived from historical transition probabilities.

At each generation step, an LLM selects one next activity from the candidates and repeats until `<END>` is selected. The suffix-generation component requires **no task-specific model training or fine-tuning** and no per-process narrative template.

## Method

### Offline preparation used in the study

- Represent process cases as direction-aware graph embeddings
- Group behaviorally similar cases with Leiden community detection
- Compute community-specific transition probabilities from the event log

### Community assignment at inference

- Compute how well the observed prefix fits each community's transition behavior
- Use the business-context query to select the most appropriate community
- Keep the selected community fixed throughout suffix generation

### Iterative suffix generation

- Retrieve the top-K plausible next activities from the selected community
- Keep only activities in the 25-activity human decision space and always include `<END>`
- Build a prompt using the query, prefix, generated suffix, and candidate list
- Ask the LLM to select one next activity
- Exclude activities already generated in the current suffix and repeat until termination

> **Repository scope:** The study selected a community using prefix-based fitness and the business-context query. This lightweight release reuses the community assignments and transition tables precomputed during the study and focuses on candidate filtering, iterative generation, archived predictions, and evaluation. The upstream case-embedding, Leiden construction, and query-aware community-assignment code are not included.

## Experimental setup

- **Dataset:** BPI Challenge 2019 Purchase-to-Pay event log
- **Activity scope:** transition probabilities computed from all 42 log activities; generated candidates restricted to 25 human-initiated P2P activities
- **Evaluation set:** 180 instances across six exception-handling categories
- **Category counts:** 15 Cancel Invoice Receipt, 21 Change Delivery Indicator, 25 Change Price, 66 Change Quantity, 36 Remove Payment Block, and 17 Vendor creates debit memo
- **Queries:** generated with category-specific guidelines using Claude Sonnet 4.6, then reviewed and refined by the authors; no ground-truth suffix activity label appears in a query
- **Generation model:** Claude Sonnet 4.6, temperature 0
- **Candidate set:** K = 10, with `<END>` always available
- **Maximum steps:** longest ground-truth suffix length + 2
- **LLM-only ablation:** same query, prefix, prompt, parsing, and stopping logic, but the full 25-activity decision space replaces the probability-ranked shortlist
- **Metrics:** multiset F1, length-normalized Damerau-Levenshtein similarity, perfect match, and perfect recall

## Key results

The tables below report the **completed 180-instance run used in the thesis**.

### Overall performance

| Method | F1 score | DL similarity |
| --- | ---: | ---: |
| SuTraN | 0.529 | 0.403 |
| Tax LSTM | 0.634 | 0.507 |
| LLM-only | 0.786 | 0.663 |
| **TPGLR** | **0.839** | **0.726** |

TPGLR improves over LLM-only by **5.3 percentage points in F1** and **6.3 points in DL similarity**, isolating the contribution of transition-probability candidate filtering beyond the business-context query.

### Category-level performance

Each cell reports **F1 / DL similarity**. TPGLR achieves the highest performance in all six exception-handling categories.

| Event category | SuTraN | Tax LSTM | LLM-only | TPGLR |
| --- | ---: | ---: | ---: | ---: |
| Cancel Invoice Receipt | 0.528 / 0.391 | 0.669 / 0.606 | 0.717 / 0.553 | **0.762 / 0.628** |
| Change Delivery Indicator | 0.461 / 0.368 | 0.553 / 0.461 | 0.661 / 0.530 | **0.761 / 0.604** |
| Change Price | 0.604 / 0.425 | 0.699 / 0.551 | 0.752 / 0.637 | **0.838 / 0.739** |
| Change Quantity | 0.497 / 0.384 | 0.617 / 0.484 | 0.776 / 0.638 | **0.802 / 0.676** |
| Remove Payment Block | 0.541 / 0.421 | 0.696 / 0.590 | 0.906 / 0.817 | **0.948 / 0.873** |
| Vendor creates debit memo | 0.598 / 0.465 | 0.545 / 0.330 | 0.837 / 0.733 | **0.914 / 0.832** |

Change Delivery Indicator shows the largest F1 gain over LLM-only (**+0.100**), while Change Price shows the largest DL-similarity gain (**+0.102**). These results show that candidate filtering contributes across different exception patterns rather than only one category.

### Exact sequence quality

**Perfect match** requires the predicted suffix to equal the ground truth in both activity content and order. **Perfect recall** requires every ground-truth activity occurrence to appear in the prediction, regardless of extra activities or ordering.

| Method | Perfect match | Perfect recall |
| --- | ---: | ---: |
| SuTraN | 11 / 180 (6.1%) | 35 / 180 (19.4%) |
| Tax LSTM | 30 / 180 (16.7%) | 52 / 180 (28.9%) |
| LLM-only | 52 / 180 (28.9%) | 113 / 180 (62.8%) |
| **TPGLR** | **75 / 180 (41.7%)** | **118 / 180 (65.6%)** |

The dominant remaining error is over-generation near termination. Many non-exact predictions contain the required activities in the correct order but append unnecessary closing activities.

## Scope and limitations

- Evaluation uses one event log and one process domain
- Business-context queries were LLM-assisted and human-reviewed rather than written directly by practitioners
- Results use one LLM and one candidate-set configuration
- The released inference demo uses precomputed community IDs rather than rerunning community assignment

## My contributions

- Designed TPGLR by combining business-context queries with transition-probability guidance
- Integrated case communities with iterative candidate filtering and termination handling
- Designed prompts for context-aware next-activity reasoning
- Constructed the 180-instance exception-handling benchmark and reviewed/refined the LLM-assisted queries
- Implemented TPGLR and the controlled LLM-only ablation
- Re-implemented Tax LSTM in PyTorch and adapted the official SuTraN implementation for the shared evaluation set
- Implemented the shared evaluation pipeline and analyzed overall, category-level, exact-match, and termination errors

## Quick start

### 1. Verify the repository

No external package or API key is required.

```bash
python scripts/self_check.py
```

The check validates the original framework figure, data counts, category distribution, transition probabilities, candidate filtering, archived result counts, recomputed metrics, local README links, source paths, and Python syntax.

### 2. Recompute metrics from the archived predictions

```bash
python src/evaluate/compute_metrics.py
```

To regenerate the machine-readable summary and the 720-row prediction table:

```bash
python src/evaluate/compute_metrics.py --json-out results/metrics_from_archive.json
python src/evaluate/export_archived_results.py
```

### 3. Inspect TPGLR candidates without an API call

```bash
python src/experiment/run_generation.py \
  --method tpglr \
  --limit 3 \
  --inspect-candidates
```

### 4. Run a small LLM demonstration

Install the API dependencies:

```bash
pip install -r requirements.txt
cp env.example .env
```

Add your Anthropic API key to `.env`, then run:

```bash
python src/experiment/run_generation.py --method tpglr --limit 3
python src/experiment/run_generation.py --method llm-only --limit 3
```

New runs are saved as `results/tpglr_rerun.pkl` or `results/llm-only_rerun.pkl`. Each successful record includes the generated suffix and the actual candidate list presented at every step. API reruns may vary across model versions even at temperature 0 and may incur usage charges.

## Data and artifacts

- `data/qa_dataset_final.pkl`: archived 180-instance evaluation object used by the scripts
- `data/evaluation_instances.csv`: human-readable evaluation set with prefix, query, community ID, and ground-truth suffix
- `data/transitions/`: six community-specific transition-probability tables
- `results/raw/`: original per-method run archives
- `results/archived_predictions.csv`: 720 human-readable method-instance predictions with metrics recomputed by the shared evaluator
- `results/metrics_from_archive.json`: machine-readable metrics recomputed from the included archives
- `models/`: archived Tax LSTM checkpoint and metadata

The `qa_dataset` field inside `qa_dataset_final.pkl` is the authoritative released evaluation set. Its separate `metadata` field is retained from an earlier preprocessing stage for provenance and is not used by the released scripts.

The original BPI Challenge 2019 XES file is not included. It is needed only for supervised-baseline preprocessing or retraining:

```text
data/BPI_Challenge_2019.xes
```

See [DATA_LICENSE.md](DATA_LICENSE.md) for dataset attribution and derivative-artifact notes.

## Optional baseline reruns

### Tax LSTM

The reference script follows the thesis setup with a chronological 2:1:1 train/validation/test split. Full training requires the original XES file and can be computationally expensive.

```bash
pip install -r requirements-baselines.txt
python src/baselines/tax_lstm_torch.py \
  --xes data/BPI_Challenge_2019.xes \
  --qa data/qa_dataset_final.pkl \
  --output outputs/tax_lstm
```

### SuTraN

SuTraN requires its [official repository](https://github.com/BrechtWts/SuffixTransformerNetwork) and the training artifacts produced by that repository.

```bash
python src/baselines/sutran_qa_eval.py \
  --sutran-dir /path/to/SuffixTransformerNetwork
```

These scripts are included as experiment references. The archived predictions in `results/raw/` are sufficient to inspect and recompute the reported comparison without retraining either baseline.

## Repository structure

```text
assets/                 original thesis framework figure
data/                   evaluation instances and transition tables
models/                 archived Tax LSTM checkpoint and metadata
results/raw/             original per-method prediction archives
results/                 human-readable predictions and recomputed metrics
scripts/                 repository integrity self-check
src/experiment/          TPGLR and LLM-only iterative generation
src/evaluate/            shared evaluation and export utilities
src/baselines/           Tax LSTM and SuTraN reference scripts
```

## Reproduction notes

- Thesis tables report the completed 180-instance run.
- The included LLM-only archive contains one transient API failure (`qa_id=10`), so it has 179 valid predictions. Recomputing the included archive yields overall DL similarity **0.661** and Vendor creates debit memo DL similarity **0.717**, rather than the thesis values **0.663** and **0.733**.
- Raw pickle files preserve the original run records. Legacy score fields inside the raw LLM archives are ignored; all displayed archive metrics are recomputed from the stored answer and prediction sequences by `src/evaluate/compute_metrics.py`.
- The shared evaluator uses multiset F1 and length-normalized optimal-string-alignment Damerau-Levenshtein similarity with adjacent transpositions.
- API reruns are not expected to be byte-for-byte identical to the archived outputs because hosted model versions and service behavior can change.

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
