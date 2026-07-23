# Released data artifacts

## `qa_dataset_final.pkl`

Archived Python object containing the 180 evaluation instances under the `qa_dataset` key. Each instance includes:

- `qa_id`
- exception event category
- precomputed `community_id`
- observed prefix (`given`)
- ground-truth suffix (`answer`)
- complete sequence and split position
- natural-language business-context query (`query`)

The `qa_dataset` field is the authoritative final release. The separate `metadata` field is retained from an earlier preprocessing stage for provenance and is not used by the released scripts.

The study selected a community using prefix-based fitness and LLM reasoning with the business-context query. The lightweight inference release reuses the stored community identifier.

## `evaluation_instances.csv`

Human-readable export of the same 180 instances with prefix, query, community ID, and ground-truth suffix. Multi-line queries are quoted according to standard CSV formatting.

## `transitions/`

Six community-specific transition tables. Each file contains empirical probabilities `P(b | a, c)` computed from the historical event log. The inference script filters candidate targets to the 25 human-initiated P2P activities while retaining probabilities estimated from the full 42-activity process.

These files are derivative artifacts of BPI Challenge 2019. See [`../DATA_LICENSE.md`](../DATA_LICENSE.md).
