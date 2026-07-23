# Archived results

- `claude_results_final2.pkl`: TPGLR predictions used for the thesis results
- `llm_only_results.pkl`: controlled LLM-only ablation predictions
- `tax_lstm_results.pkl`: Tax LSTM predictions
- `sutran_qa_results.pkl`: SuTraN predictions
- `archived_predictions.csv`: human-readable export of all method-instance predictions

Run the shared evaluator from the repository root:

```bash
python src/evaluate/compute_metrics.py
```

The archived LLM-only run contains one transient API failure. The completed run reported in the thesis achieved DL similarity 0.663; the included archive recomputes to 0.661.
