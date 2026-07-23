# Released data artifacts

## `qa_dataset_final.pkl`

Dictionary containing 180 evaluation instances under the `qa_dataset` key. Each instance includes:

- `qa_id`
- exception event category
- precomputed `community_id`
- observed prefix (`given`)
- target suffix (`answer`)
- natural-language business-context query (`query`)

The community identifier is the assignment used in the study. The thesis method obtains this assignment from prefix-based community fitness and LLM reasoning with the business-context query; the lightweight released demo reuses the stored identifier.

## `transitions/`

Six community-specific transition tables. Each file contains empirical transition probabilities `P(b | a, c)` used to retrieve candidate next activities.

These are derivative artifacts of the BPI Challenge 2019 dataset. See [`../DATA_LICENSE.md`](../DATA_LICENSE.md).
