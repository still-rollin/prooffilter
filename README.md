# ProofFilter

A research prototype for filtering and validating Lean proofs,
built on top of LeanDojo v2.

## Structure
- `generate_data.py` — dataset generation
- `train_filter.py` — train proof filter
- `validate_new.py` — evaluate on unseen theorems
- `structural_data_lib/` — AST / structural features
- `raid/` — proof search and mutation logic

## Requirements
- Lean 4
- Python 3.10+
- LeanDojo v2

## Status
Experimental / research code.
