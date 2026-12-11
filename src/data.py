"""AG News topic classification data (World / Sports / Business / Sci/Tech).

Downloaded once from Hugging Face and saved as a small CSV so every experiment uses the same rows.
"""
from pathlib import Path
import pandas as pd

LABELS = ["World", "Sports", "Business", "Sci/Tech"]
DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def load(n_test=200, n_pool=200, seed=42, path=None):
    """Returns (test_df, example_pool_df) with columns text, label."""
    path = Path(path) if path else DATA_DIR / "ag_news_sample.csv"
    if not path.exists():
        from datasets import load_dataset
        ds = load_dataset("fancyzhx/ag_news")
        test = ds["test"].to_pandas().groupby("label").sample(n_test // 4, random_state=seed)
        pool = ds["train"].to_pandas().groupby("label").sample(n_pool // 4, random_state=seed)
        df = pd.concat([test.assign(split="test"), pool.assign(split="pool")])
        df["label"] = df["label"].map(dict(enumerate(LABELS)))
        path.parent.mkdir(exist_ok=True)
        df[["text", "label", "split"]].to_csv(path, index=False)
    df = pd.read_csv(path)
    test = df[df["split"] == "test"].sample(frac=1, random_state=seed).head(n_test).reset_index(drop=True)
    pool = df[df["split"] == "pool"].reset_index(drop=True)
    return test, pool
