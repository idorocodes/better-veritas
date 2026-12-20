from pathlib import Path
import pandas as pd
from datasets import load_dataset

CACHE_DIR = Path(__file__).parent / "cache"
TRAIN_CACHE = CACHE_DIR / "fakenews_train_df.pkl"
TEST_CACHE = CACHE_DIR / "fakenews_test_df.pkl"

LABEL_MAP = {0: "Fake", 1: "Real"}


def _build_cache():
    dataset = load_dataset("GonzaloA/fake_news")

    train_df = dataset["train"].to_pandas()[["text", "label"]].dropna()
    train_df["category"] = train_df["label"].map(LABEL_MAP)

    test_df = dataset["test"].to_pandas()[["text", "label"]].dropna()
    test_df["category"] = test_df["label"].map(LABEL_MAP)

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    train_df.to_pickle(TRAIN_CACHE)
    test_df.to_pickle(TEST_CACHE)


def get_tr_data(force_refresh: bool = False) -> pd.DataFrame:
    if force_refresh or not TRAIN_CACHE.exists():
        _build_cache()
    return pd.read_pickle(TRAIN_CACHE)


def get_te_data(force_refresh: bool = False) -> pd.DataFrame:
    if force_refresh or not TEST_CACHE.exists():
        _build_cache()
    return pd.read_pickle(TEST_CACHE)