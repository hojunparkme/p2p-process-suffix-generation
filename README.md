# Zero-Shot Process Suffix Generation via Transition Probability-Guided LLM Reasoning

Predict the remaining activity sequence of a running business process — with no training, no annotation, and a natural-language description of what is actually going on in the case.

**Ho Jun Park** | Industrial and Information Systems Engineering, Soongsil University

[![License](https://img.shields.io/badge/license-MIT-yellow.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![Dataset](https://img.shields.io/badge/dataset-BPI%20Challenge%202019-green.svg)](https://doi.org/10.4121/uuid:d06aff4b-79f0-45e6-8ec8-e19730c248f1)

---

[![Framework Architecture](assets/framework.svg)](assets/framework.svg)

---

## Overview

Supervised approaches to predictive process monitoring are structurally limited to the prefix sequence — they predict the most statistically likely continuation from historical patterns, with no mechanism to account for the actual business context of a running case. Two cases with identical prefix sequences may require entirely different resolution paths depending on the underlying business problem, yet a supervised model receiving identical inputs produces identical predictions.

**Key insight:** Process participants already possess contextual knowledge about their current situation. Our framework captures this knowledge through a natural language query and combines it with transition probability-based candidate filtering to guide an LLM in generating the complete activity suffix — without any model training or expert annotation.

Evaluated on the BPI Challenge 2019 dataset (251,734 cases, 42 activities), our method outperforms supervised baselines including Tax LSTM and SuTraN across all six event categories on both Damerau-Levenshtein similarity and F1.

---

## Results

| Method | F1 score | DL similarity |
| --- | --- | --- |
| SuTraN (2024) | 0.529 | 0.403 |
| Tax LSTM (2017) | 0.634 | 0.507 |
| LLM-only (ablation) | 0.786 | 0.663 |
| **TPGLR (ours)** | **0.839** | **0.726** |

The LLM-only ablation removes transition probability filtering while keeping the contextual query, isolating how much of the gain comes from candidate filtering rather than from the LLM alone.

| Event category | SuTraN | Tax LSTM | LLM-only | TPGLR |
| --- | --- | --- | --- | --- |
| Cancel invoice receipt | 0.528 / 0.391 | 0.669 / 0.606 | 0.717 / 0.553 | **0.762 / 0.628** |
| Change delivery indicator | 0.461 / 0.368 | 0.553 / 0.461 | 0.661 / 0.530 | **0.761 / 0.604** |
| Change price | 0.604 / 0.425 | 0.699 / 0.551 | 0.752 / 0.637 | **0.838 / 0.739** |
| Change quantity | 0.497 / 0.384 | 0.617 / 0.484 | 0.776 / 0.638 | **0.802 / 0.676** |
| Remove payment block | 0.541 / 0.421 | 0.696 / 0.590 | 0.906 / 0.817 | **0.948 / 0.873** |
| Vendor creates debit memo | 0.598 / 0.465 | 0.545 / 0.330 | 0.837 / 0.733 | **0.914 / 0.832** |

*(F1 / DL similarity)*

### Strict match

Aggregate similarity is a lenient view: a suffix can score well while still being wrong. Counting only exact hits:

| Method | Perfect match | Perfect recall |
| --- | --- | --- |
| SuTraN (2024) | 11 / 180 (6.1%) | 35 / 180 (19.4%) |
| Tax LSTM (2017) | 30 / 180 (16.7%) | 52 / 180 (28.9%) |
| LLM-only (ablation) | 52 / 180 (28.9%) | 113 / 180 (62.8%) |
| **TPGLR (ours)** | **75 / 180 (41.7%)** | **118 / 180 (65.6%)** |

Perfect match requires the generated suffix to equal the ground truth exactly; perfect recall requires every ground-truth activity to appear. The gap between the two columns is informative — for 32 of the 43 imperfect-match cases, TPGLR produced the correct activities in the correct order but appended extra closing activities, so termination is the dominant remaining error mode rather than misordering.

Evaluation uses the same 180 QA cases sampled proportionally from the six exception categories (seed 42). DL similarity is Damerau-Levenshtein, which counts transpositions as single edits — appropriate here, since swapping two adjacent activities is a far smaller process error than deleting one.

---

## Setup

1. Clone the repository

   ```bash
   git clone https://github.com/hojunparkme/p2p-process-suffix-generation.git
   cd p2p-process-suffix-generation
   ```

2. Install dependencies

   ```bash
   pip install anthropic python-dotenv numpy
   ```

3. Create a `.env` file

   ```bash
   ANTHROPIC_API_KEY=your_api_key_here
   ```

4. Download [BPI Challenge 2019](https://doi.org/10.4121/uuid:d06aff4b-79f0-45e6-8ec8-e19730c248f1) and place `BPI_Challenge_2019.xes` in `data/`

---

## Usage

Run our framework:

```bash
cd src/experiment && python claude_experiment_final2.py
```

Writes per-case predictions to `results/`. Each record holds the prefix, the contextual query, the filtered candidate set, the generated suffix, and the ground-truth suffix.

Score any result file:

```bash
python src/compute_metrics.py results/<result_file>.json
```

Prints DL similarity and F1 overall and per event category — the numbers in the tables above.

Run the Tax LSTM baseline:

```bash
cd src/baselines && python tax_lstm_torch.py
```

SuTraN evaluation (requires the [official repository](https://github.com/BrechtWts/SuffixTransformerNetwork)):

```bash
cd src/baselines && python sutran_qa_eval.py
```

---

## Repository layout

```
src/experiment/     our framework
src/baselines/      Tax LSTM (reimplemented in PyTorch) and SuTraN evaluation
src/compute_metrics.py   scoring — reproduces every number in the tables
data/               BPI Challenge 2019 event log (download separately)
models/             trained baseline checkpoints
results/            per-case predictions
assets/             figures
```

---

## Notes on reproduction

- Baseline results are re-run, not copied from the original papers. Tax LSTM was reimplemented in PyTorch from the Python 2 original; SuTraN was run through its official repository.
- QA evaluation uses dummy timestamps at one-hour intervals, a consequence of case-ID mapping limits in the QA subset. Timing is not used by any method under comparison.
- LLM outputs vary slightly between runs, so re-running the framework will not reproduce the tables to the third decimal. One transient API failure during the original run leaves the reproducible LLM-only "Vendor creates debit memo" DL at 0.717 against the 0.733 reported above.
- DL similarity is computed with Damerau-Levenshtein throughout. Scoring the same predictions with plain Levenshtein lowers DL for the LLM-based methods by roughly 0.01–0.04 and leaves F1 unchanged, since transpositions then cost two edits instead of one.

---

## Citation

```bibtex
@mastersthesis{park2026tpglr,
  title={Transition Probability-Guided LLM Reasoning for Zero-Shot Process Suffix Generation},
  author={Park, Ho Jun},
  school={Soongsil University},
  year={2026}
}
```

---

## License

MIT — see [LICENSE](LICENSE). The BPI Challenge 2019 event log is distributed by 4TU.ResearchData under its own terms and is not redistributed here.

---

## Related Work

* Tax et al. (2017) — Predictive Business Process Monitoring with LSTM Neural Networks, CAiSE
* Wuyts et al. (2024) — SuTraN: Encoder-Decoder Transformer for Suffix Prediction, ICPM
* Bukhsh et al. (2021) — ProcessTransformer: Predictive Business Process Monitoring with Transformer
* Rama-Maneiro et al. (2021) — Deep Learning for Predictive Business Process Monitoring: Review and Benchmark, IEEE TSC
* Pasquadibisceglie et al. (2024) — LUPIN: LLM Approach for Activity Suffix Prediction, ICPM
* Oved et al. (2025) — SNAP: Semantic Stories for Next Activity Prediction, AAAI
* Casciani et al. (2026) — Enhancing Next Activity Prediction with RAG, Information Systems
* Park et al. (in press) — Structure-Preserving Process Case Embeddings via Directed Graph Convolutional Networks, ICICIC 2025
* van Dongen (2019) — BPI Challenge 2019 Dataset, 4TU
