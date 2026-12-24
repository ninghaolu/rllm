"""Rebuild the strict FinQA prompt split from the upstream CSV and frozen evidence review."""

import argparse
import ast
import csv
import hashlib
import io
import json
import re
import tarfile
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from scope import DISTINCT, MERGE, scope

SOURCE_REV = "33f2eb380e6cba84b8df2dd831d33c4ded8f6093"
SOURCE_HASH = "58856bf8c8d02b11b46c62b032afb1b7a536e25a9c8da279a430ff1071614914"
ENCODER_REV = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
RELEASE_HASH = "36dff9a2744e0e7b6733260e7ceac6fc68903079a122cbe9d5564b4c83a05d4b"


def source_rows(csv_path):
    if csv_path:
        data = csv_path.read_bytes()
    else:
        from huggingface_hub import hf_hub_download

        archive = hf_hub_download("rLLM/rLLM-FinQA-Dataset", "data.tar.gz", repo_type="dataset", revision=SOURCE_REV)
        with tarfile.open(archive) as tar:
            data = tar.extractfile("data/train_finqa.csv").read()
    if hashlib.sha256(data).hexdigest() != SOURCE_HASH:
        raise ValueError("The review IDs require the original single-table train_finqa.csv")
    return {int(row["id"]): row for row in csv.DictReader(io.StringIO(data.decode("utf-8")))}


def words(text):
    return re.findall(r"[^\W\d_]+|\d+(?:[.,]\d+)*|[%$€£¥]", unicodedata.normalize("NFKC", text).casefold())


def template(text, company):
    issuer = re.escape(company.casefold()).replace("_", r"[_ -]")
    body = re.sub(r"(?<!\w)" + issuer + r"(?!\w)", " company ", text.casefold())
    tokens = words(body)
    for i, token in enumerate(tokens):
        if token[0].isdigit():
            tokens[i] = "YEAR" if re.fullmatch(r"(19|20)\d\d", token) else "NUM"
    return " ".join(tokens)


def formula_shape(expression):
    """Rename cell variables in order of first use, preserving subtraction and reused operands."""
    labels = {}

    class Rename(ast.NodeTransformer):
        def visit_Name(self, node):
            node.id = labels.setdefault(node.id, f"v{len(labels)}")
            return node

    return ast.unparse(Rename().visit(ast.parse(expression, mode="eval")))


def embeddings(bodies):
    """Mean-pool the same pinned MiniLM model as in the original CPU scan."""
    import numpy as np
    import torch
    from transformers import AutoModel, AutoTokenizer

    name = "sentence-transformers/all-MiniLM-L6-v2"
    tokenizer = AutoTokenizer.from_pretrained(name, revision=ENCODER_REV)
    model = AutoModel.from_pretrained(name, revision=ENCODER_REV, use_safetensors=True).eval().cpu()
    ids = [tokenizer.encode(text, add_special_tokens=True, verbose=False) for text in bodies]
    if max(map(len, ids)) > 256:
        raise ValueError("Unexpected long question in the reviewed single-table split")
    order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
    vectors = np.empty((len(ids), model.config.hidden_size), dtype=np.float64)
    with torch.inference_mode():
        for start in range(0, len(order), 32):
            indices = order[start : start + 32]
            batch = tokenizer.pad([{"input_ids": ids[i]} for i in indices], padding=True, return_tensors="pt")
            hidden = model(**batch).last_hidden_state
            # L2 normalization cancels the token count in the mean.
            vectors[indices] = (hidden * batch.attention_mask.unsqueeze(-1)).sum(1).numpy()
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    if not np.isfinite(vectors).all():
        raise ValueError("Invalid embedding")
    return vectors


def candidates(bodies, vectors):
    """Check every unordered pair. Keep numbers in both similarity measures."""
    import numpy as np

    grams = []
    index = defaultdict(list)
    for i, body in enumerate(bodies):
        text = " ".join(words(body))
        grams.append({text[j : j + 3] for j in range(len(text) - 2)})
        for gram in grams[-1]:
            index[gram].append(i)
    postings = {g: np.asarray(v, dtype=np.int32) for g, v in index.items()}
    sizes = np.array(list(map(len, grams)))
    cosine = vectors @ vectors.T
    for i, group in enumerate(grams):
        if not group:
            raise ValueError("Cannot compare an empty trigram set")
        shared = np.bincount(np.concatenate([postings[g] for g in group]), minlength=len(grams))
        jaccard = shared / (sizes + sizes[i] - shared)
        for j in np.flatnonzero((cosine[i, :i] >= 0.95) | (jaccard[:i] >= 0.80)):
            yield int(j), i


def select(raw, review, bodies, pairs):
    """Use direct matches to retained representatives, avoiding transitive merges."""
    templates = {i: template(body, raw[i]["company"]) for i, body in bodies.items()}
    scopes = {i: scope(t) for i, t in templates.items()}
    shapes = {i: formula_shape(review[i]["expression"]) for i in bodies}
    companies = Counter(raw[i]["company"] for i in bodies)

    def rank(i):
        row = review[i]
        tie = hashlib.sha256(f"single:train:{i}".encode()).digest()
        return (-int(row["paths"]), -int(row["second_check"]), -int(row["cells"]), companies[raw[i]["company"]], tie)

    def scope_pair(i, j):
        return tuple(sorted((scopes[i], scopes[j])))

    approved = {scope_pair(i, j) for i, j in MERGE}
    protected = {scope_pair(i, j) for i, j in DISTINCT}
    neighbors = defaultdict(set)
    for i, j in pairs:
        if templates[i] == templates[j] or raw[i]["company"] == raw[j]["company"]:
            continue
        pair = scope_pair(i, j)
        if pair in protected or (scopes[i] != scopes[j] and pair not in approved):
            continue
        if review[i]["unit"] == review[j]["unit"] and shapes[i] == shapes[j]:
            neighbors[i].add(j)
            neighbors[j].add(i)

    decisions = {}
    leaders = {}
    kept = set()
    for i in sorted(bodies, key=rank):
        key = templates[i]
        if key in leaders:
            j = leaders[key]
            decisions[i] = ("identical_body" if bodies[i] == bodies[j] else "masked_template", j)
        elif matches := neighbors[i] & kept:
            decisions[i] = ("guarded_paraphrase", min(matches, key=rank))
        else:
            leaders[key] = i
            kept.add(i)

    # Reviewed wording can separate questions that had the same original template.
    original = {}
    for i in sorted(kept, key=rank):
        key = template(raw[i]["question"], raw[i]["company"])
        j = original.setdefault(key, i)
        decisions[i] = ("keep" if i == j else "original_template", j)
    return decisions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, help="Local upstream train_finqa.csv. Defaults to the pinned Hugging Face archive.")
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    args = parser.parse_args()
    raw = source_rows(args.csv)
    with Path(__file__).with_name("review.csv").open(encoding="utf-8", newline="") as f:
        review = {int(r["id"]): r for r in csv.DictReader(f)}
    if review.keys() != raw.keys():
        raise ValueError("Review IDs differ from the source")
    bodies = {i: review[i]["revised_question"] or row["question"] for i, row in raw.items() if review[i]["status"] == "eligible"}
    ids, texts = list(bodies), list(bodies.values())
    pairs = [(ids[a], ids[b]) for a, b in candidates(texts, embeddings(texts))]
    decisions = select(raw, review, bodies, pairs)
    selected = [i for i in ids if decisions[i][0] == "keep"]
    prompts = []
    for i in selected:
        company = raw[i]["company"]
        question = f"For company `{company}`, here is the question: {bodies[i]}"
        prompts.append(dict(question_id=f"single:train:{i}", company=company, question=question))
    payload = "".join(json.dumps(q, ensure_ascii=False) + "\n" for q in prompts).encode()
    print(f"{len(raw)} source rows, {len(ids)} reviewed, {len(pairs)} candidate pairs")
    print(dict(Counter(action for action, _ in decisions.values())))
    if hashlib.sha256(payload).hexdigest() != RELEASE_HASH:
        raise ValueError("Selected prompts differ from the training release")
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "questions.jsonl").write_bytes(payload)
    with (args.out / "decisions.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "action", "matched_id"])
        for i in raw:
            writer.writerow([i, *decisions.get(i, (review[i]["status"], ""))])
    print(f"Verified {len(selected)} prompts against the training release.")


if __name__ == "__main__":
    main()
