# FinQA data deduplication

We started with **4,030 single-table questions**. Source review excluded 980, and deduplication removed another 551. The final **2,499 questions** cover 131 companies and 20 calculation categories. We set aside the 991 multi-table questions for this single-table run.

[Original dataset](https://huggingface.co/datasets/rLLM/rLLM-FinQA-Dataset) · [Filtered training split](https://huggingface.co/datasets/MikhailBird/FinQA-Strict-2499) · [Deduplication code](cookbooks/finqa/dedup/)

## What we removed

Removing company prefixes exposed 215 groups of identical questions, 206 spanning multiple companies. For example, AbbVie and Cloudflare both asked for year-over-year growth in US long-lived assets. We kept the Cloudflare example.

| Filter | Removed | Remaining |
|---|---:|---:|
| Original single-table training split | — | 4,030 |
| Held-out companies or potential table overlap | 762 | 3,268 |
| Unsupported answers, unresolved evidence or redundant references | 211 | 3,057 |
| Five repeated calculations and two ambiguous questions | 7 | 3,050 |
| Identical question bodies after review | 235 | 2,815 |
| Additional matches after masking company names, years and numbers | 137 | 2,678 |
| Paraphrases with matching calculation scope, units and formula structure | 112 | 2,566 |
| Extra examples sharing an original template after wording edits | 67 | **2,499** |

We checked answers against source cells, formulas and units before deduplication. For the 3,050 reviewed questions, we compared every pair. Character trigram Jaccard similarity ≥ 0.80 or MiniLM cosine similarity ≥ 0.95 flagged candidates. For paraphrases, we also required different companies and matching financial calculations. We favored examples with stronger supporting evidence.


## Training and final results

We trained Qwen3-4B-Instruct-2507 with GRPO for **2.36 effective epochs** (23 batches × 256 prompts ÷ 2,499 questions). We trained for fewer epochs than the [official run](https://rllm-project.com/posts/finqa.md), which reports enough trajectories for about 7.62 effective passes.

We measured Pass@1 locally on both public Snorkel benchmarks using Terra grading.

| Model | Finance | Finance Reasoning |
|---|---:|---:|
| Starting Qwen | 113/290 (38.97%) | 12/79 (15.19%) |
| Previous GRPO, 3,057 questions | 173/290 (59.66%) | 19/79 (24.05%) |
| Strict GRPO, 2,499 questions | 176/290 (60.69%)** | 18/79 (22.78%) |
| Released rLLM-FinQA-4B | 192/290 (66.21%) | 27/79 (34.18%) |

At the same rollout budget, strict GRPO got three more Finance answers and one fewer Reasoning answer correct than the previous run. Both differences are small, and the smaller training pool increased exposure per question.
