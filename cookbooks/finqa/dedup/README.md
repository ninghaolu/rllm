# Reproduce the FinQA split

From the repository root, run with Python 3.11 and a CPU build of PyTorch.

```bash
python -m pip install torch transformers numpy huggingface_hub
OMP_NUM_THREADS=2 python cookbooks/finqa/dedup/deduplicate.py --out strict-split
```

The script fetches the pinned [rLLM source archive](https://huggingface.co/datasets/rLLM/rLLM-FinQA-Dataset/tree/33f2eb380e6cba84b8df2dd831d33c4ded8f6093) and [MiniLM encoder](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41). To use an extracted archive, add `--csv /path/to/data/train_finqa.csv`. Choose a new output directory.

- `questions.jsonl` contains the 2,499 prompts in training-pool order. The script verifies their SHA-256 digest before writing. For numeric labels and units, join the [published split](https://huggingface.co/datasets/MikhailBird/FinQA-Strict-2499) on `question_id`.
- `decisions.csv` lists all 4,030 single-table source IDs, the reason each was kept or excluded, and any direct match. A representative can itself be dropped by the final original-template filter. Source ID `48` corresponds to `single:train:48`.

## Where the review enters

[review.csv](review.csv) freezes the source review. It records eligibility, wording edits, units, the first formula, evidence path count, second-check flag and source cell count. Its edited questions derive from the original rLLM dataset under Apache 2.0. The script uses these annotations to replay deduplication. It does not redo the underlying financial audit or use benchmark scores to select rows.

[scope.py](scope.py) records wording equivalences and exceptions. For paraphrases, two formulas must have the same structure after renaming cell variables. For example, `a / b` differs from `a / (a + b)`. The stricter template filters can still remove questions whose formulas differ.

Representatives are ranked by evidence paths, second-check confirmation, cell count, then preference for less represented companies. A hash of the source ID breaks ties. The final check limits each original and revised template to one row.
