# Archived results

## Human-readable files

- `archived_predictions.csv`: 720 method-instance rows with F1 and DL similarity recomputed by the shared evaluator
- `metrics_from_archive.json`: machine-readable overall and category-level metrics recomputed from the included archives

## Raw archives

The original run records are preserved in `raw/`:

- `tpglr_results.pkl`
- `llm_only_results.pkl`
- `tax_lstm_results.pkl`
- `sutran_results.pkl`

Raw pickle files preserve the original records for provenance. Legacy score fields inside the two LLM archives are not used, because some were produced before the final adjacent-transposition metric was consolidated. The shared evaluator always recomputes metrics from the stored answer and prediction sequences.

Run from the repository root:

```bash
python src/evaluate/compute_metrics.py
python src/evaluate/export_archived_results.py
```

The included LLM-only archive contains one transient API failure (`qa_id=10`) and therefore has 179 valid outputs. The completed thesis run used all 180 instances. Consequently, the included archive recomputes to overall DL similarity `0.661` and Vendor creates debit memo DL similarity `0.717`, while the thesis reports `0.663` and `0.733`.
