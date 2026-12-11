"""Run every prompting technique on the same test set and compare them.

    python run_experiments.py --n 200                 # real run with Gemini
    python run_experiments.py --n 40 --provider mock  # dry run, no API key needed
"""
import argparse
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from src.data import LABELS, load
from src.llm import LLM
from src.techniques import TECHNIQUES, chain_of_thought, majority, parse

RESULTS = Path("results")


def mock_answer(prompt, json_mode=False, temperature=0.0, seed=0, **_):
    """Keyword guesser that answers in the format each prompt asks for - only for testing the pipeline."""
    story = prompt.rsplit("Story:", 1)[-1].lower() if "Story:" in prompt else prompt.lower()
    keys = {"Sports": ["game", "team", "season", "coach", "win", "cup"], "Business": ["stock", "profit", "market", "oil", "shares"],
            "Sci/Tech": ["software", "internet", "microsoft", "space", "computer", "google"]}
    scores = {k: sum(w in story for w in v) for k, v in keys.items()}
    label = max(scores, key=scores.get) if max(scores.values()) else "World"
    if temperature > 0 and random.Random(seed).random() < 0.2:
        label = random.Random(seed).choice(LABELS)
    if json_mode:
        return f'{{"section": "{label}", "confidence": "medium", "keywords": []}}'
    if "Answer:" in prompt:
        return f"The story is about something.\nAnswer: {label}"
    return label


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--provider", default="gemini", choices=["gemini", "mock"])
    ap.add_argument("--data", default=None, help="optional local CSV (text,label,split)")
    ap.add_argument("--sc-samples", type=int, default=5)
    args = ap.parse_args()

    test, pool = load(n_test=args.n, path=args.data)
    examples = pool.groupby("label").sample(2, random_state=1)   # 8 few-shot examples, 2 per class
    llm = LLM(args.provider, mock_fn=mock_answer)
    RESULTS.mkdir(exist_ok=True)

    rows, preds = [], {"text": test["text"], "label": test["label"]}
    for name, fn in TECHNIQUES.items():
        t0, out, chars, lat = time.time(), [], 0, []
        for text in test["text"]:
            prompt, opts = fn(text, examples=examples)
            r = llm.generate(prompt, **opts)
            out.append(parse(name, r["text"])); chars += len(prompt) + len(r["text"]); lat.append(r["latency_s"])
        preds[name] = out
        rows.append(summary(name, test["label"], out, chars, lat))
        print(f"{name:22s} acc={rows[-1]['accuracy']:.3f}  ({time.time() - t0:.0f}s)")

    # self-consistency: several reasoning samples, majority vote
    out, chars, lat = [], 0, []
    for text in test["text"]:
        prompt, _ = chain_of_thought(text)
        votes = []
        for s in range(args.sc_samples):
            r = llm.generate(prompt, temperature=0.7, seed=s)
            votes.append(parse("7_self_consistency", r["text"])); chars += len(prompt) + len(r["text"]); lat.append(r["latency_s"])
        out.append(majority(votes))
    preds["7_self_consistency"] = out
    rows.append(summary("7_self_consistency", test["label"], out, chars, lat))
    print(f"{'7_self_consistency':22s} acc={rows[-1]['accuracy']:.3f}")

    res = pd.DataFrame(rows).set_index("technique")
    res.to_csv(RESULTS / "results.csv")
    pd.DataFrame(preds).to_csv(RESULTS / "predictions.csv", index=False)
    plot(res)
    print("\n" + res.round(3).to_markdown())


def summary(name, y, pred, chars, lat):
    p = [x if x else "INVALID" for x in pred]
    return {"technique": name, "accuracy": accuracy_score(y, p), "macro_f1": f1_score(y, p, labels=LABELS, average="macro"),
            "invalid_rate": sum(x is None for x in pred) / len(pred),
            "approx_tokens_per_item": round(chars / 4 / len(pred)), "avg_latency_s": round(sum(lat) / len(lat), 2)}


def plot(res):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    res["accuracy"].plot.barh(ax=axes[0], color="steelblue", title="Accuracy by technique")
    axes[0].set_xlim(max(0, res["accuracy"].min() - 0.1), 1)
    axes[1].scatter(res["approx_tokens_per_item"], res["accuracy"])
    for n, r in res.iterrows():
        axes[1].annotate(n, (r["approx_tokens_per_item"], r["accuracy"]), fontsize=8)
    axes[1].set_xlabel("approx tokens per item (cost)"); axes[1].set_ylabel("accuracy"); axes[1].set_title("Accuracy vs cost")
    plt.tight_layout(); plt.savefig(RESULTS / "techniques.png", dpi=120)


if __name__ == "__main__":
    main()
