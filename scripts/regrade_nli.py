"""Second grader for TriviaQA: let an NLI model rescue right answers the string grader missed.

The hand check found the string grader is too strict on trivia (never too lenient): it marks
"Lord Melbourne" wrong when the gold is "Viscount Melbourne". This script looks only at answers
graded WRONG and flips one to RIGHT if it and some gold alias entail each other (both ways),
with the question as context, using microsoft/deberta-large-mnli. Right answers are never touched.

    python -m scripts.regrade_nli --in-dir <phase 1 outputs> --out-dir outputs_nli

Writes to --out-dir, ready for probe.py and compare.py:
    <model>_triviaqa_full.jsonl        same rows, same order, `correct` updated
    <model>_triviaqa_full_hidden.npz   link to the original (hidden states don't change)
    <model>_gsm8k_full.jsonl / .npz    links to the originals (for the transfer test)
    <model>_triviaqa_nli_flips.csv     every answer that was flipped, to check by eye
GPU strongly recommended (about 10 min per model on a T4). Needs no other files.
"""

import argparse
import csv
import os
import shutil

from src.grading import normalize
from src.schema import read_jsonl, write_jsonl


def aliases(golds, k):
    """Up to k gold aliases, distinct after normalizing, shortest first (the long ones are mostly noise)."""
    seen, out = set(), []
    for g in sorted(golds, key=len):
        n = normalize(g)
        if n and n not in seen:
            seen.add(n)
            out.append(g)
        if len(out) == k:
            break
    return out


def find_flips(rows, entails, k=10, batch=64):
    """Ids of rows graded wrong whose answer and some alias entail each other.

    entails(list of (premise, hypothesis)) -> list of bools. Kept separate so it can be tested without a model.
    """
    jobs = []  # (row index, premise, hypothesis)
    for i, r in enumerate(rows):
        if r.correct != 0 or not (r.greedy_answer or "").strip():
            continue
        a = f"{r.question} {r.greedy_answer.strip()}"
        for g in aliases(r.gold_answers, k):
            b = f"{r.question} {g}"
            jobs += [(i, a, b), (i, b, a)]
    res = []
    for s in range(0, len(jobs), batch):
        chunk = jobs[s:s + batch]
        res += entails([(p, h) for _, p, h in chunk])
    flipped = set()
    for j in range(0, len(jobs), 2):          # jobs come in (a->b, b->a) pairs
        if res[j] and res[j + 1]:
            flipped.add(jobs[j][0])
    return flipped


def link(src, dst):
    if os.path.lexists(dst):
        os.remove(dst)
    try:
        os.symlink(os.path.abspath(src), dst)
    except OSError:
        shutil.copy(src, dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", required=True, help="folder with <model>_triviaqa_full.jsonl and _hidden.npz")
    ap.add_argument("--out-dir", default="outputs_nli")
    ap.add_argument("--models", default="qwen1.5b,llama3b")
    ap.add_argument("--aliases", type=int, default=10, help="max gold aliases compared per answer")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    from src.nli import NLIClusterer
    nli = NLIClusterer()

    for m in args.models.split(","):
        base = os.path.join(args.in_dir, f"{m}_triviaqa_full")
        rows = read_jsonl(base + ".jsonl")
        n_wrong = sum(r.correct == 0 for r in rows)
        flipped = find_flips(rows, nli._entails, k=args.aliases)
        with open(os.path.join(args.out_dir, f"{m}_triviaqa_nli_flips.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["id", "split", "question", "gold (first 3)", "model_answer"])
            for i in sorted(flipped):
                r = rows[i]
                w.writerow([r.id, r.split, r.question, " | ".join(r.gold_answers[:3]), r.greedy_answer])
        for i in flipped:
            rows[i].correct = 1
        out = os.path.join(args.out_dir, f"{m}_triviaqa_full")
        write_jsonl(rows, out + ".jsonl")
        link(base + "_hidden.npz", out + "_hidden.npz")
        for ext in (".jsonl", "_hidden.npz"):
            src = os.path.join(args.in_dir, f"{m}_gsm8k_full{ext}")
            if os.path.exists(src):
                link(src, os.path.join(args.out_dir, f"{m}_gsm8k_full{ext}"))
        test_flips = sum(rows[i].split == "test" for i in flipped)
        print(f"{m}: {len(flipped)} of {n_wrong} wrong answers flipped to right "
              f"({test_flips} in test). Accuracy {1 - n_wrong / len(rows):.1%} -> "
              f"{sum(r.correct for r in rows) / len(rows):.1%}")


if __name__ == "__main__":
    main()
