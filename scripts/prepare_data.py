"""Convert raw datasets to a common format under data/processed/<dataset>/.

multiclass : train/val/test.csv with columns [text, label]
multilabel : train/val/test.csv with columns [id, text, <one 0/1 column per label>]
Each dataset folder also gets label_names.json (column order = class order).
Text is kept raw: the paper does not describe any cleaning beyond tokenization.
"""
import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW, OUT = ROOT / "data" / "raw", ROOT / "data" / "processed"
TABLE7_TOTAL = {"emotion": 5052, "irony": 4601, "caves": 9921, "bangla": 80098, "ohsumed": 13929}


def save(name, splits, label_names, task):
    out = OUT / name
    out.mkdir(parents=True, exist_ok=True)
    for s, df in splits.items():
        assert df["text"].str.strip().ne("").all(), f"{name}/{s}: empty text found"
        df.to_csv(out / f"{s}.csv", index=False)
    (out / "label_names.json").write_text(json.dumps(label_names, indent=2), encoding="utf-8")
    total = sum(len(d) for d in splits.values())
    ok = "OK" if total == TABLE7_TOTAL[name] else "MISMATCH"
    sizes = ", ".join(f"{s}={len(d)}" for s, d in splits.items())
    print(f"[{name}] {task}, C={len(label_names)}, {sizes}, total={total} (paper {TABLE7_TOTAL[name]}) -> {ok}")


def prep_tweet_eval(name, label_names):
    src = RAW / name
    if not (src / "train.csv").exists():
        print(f"[{name}] raw files missing, skipping (run scripts/download_data.py)")
        return
    splits = {}
    for raw_s, s in [("train", "train"), ("validation", "val"), ("test", "test")]:
        df = pd.read_csv(src / f"{raw_s}.csv")[["text", "label"]].copy()
        df["text"] = df["text"].astype(str)
        splits[s] = df
    save(name, splits, label_names, "multiclass")
    for s, df in splits.items():
        print(f"    {s}: {df.label.value_counts().sort_index().to_dict()}")


CAVES_LABELS = ["conspiracy", "country", "ineffective", "ingredients", "mandatory",
                "pharma", "political", "religious", "rushed", "side-effect", "unnecessary"]


def prep_caves():
    src = RAW / "caves" / "labelled_tweets" / "csv_labels"
    if not (src / "train.csv").exists():
        print("[caves] raw files missing, skipping")
        return
    splits, unknown, all_ids = {}, set(), []
    for s in ["train", "val", "test"]:
        df = pd.read_csv(src / f"{s}.csv", dtype={"ID": str})
        toks = df["labels"].astype(str).str.split()
        for t in toks:
            unknown |= {x for x in t if x != "none" and x not in CAVES_LABELS}
        mat = pd.DataFrame([[int(c in t) for c in CAVES_LABELS] for t in toks], columns=CAVES_LABELS)
        splits[s] = pd.concat([df[["ID", "text"]].rename(columns={"ID": "id"}).reset_index(drop=True), mat], axis=1)
        splits[s]["text"] = splits[s]["text"].astype(str)
        all_ids += df["ID"].tolist()
    assert not unknown, f"unexpected CAVES labels: {unknown}"
    assert len(all_ids) == len(set(all_ids)), "duplicate IDs across splits"
    save("caves", splits, CAVES_LABELS, "multilabel")
    allm = pd.concat(splits.values())[CAVES_LABELS]
    n_none = int((allm.sum(axis=1) == 0).sum())
    print(f"    avg labels/tweet (none counts as 0): {allm.sum(axis=1).mean():.3f}  (paper: 1.16)")
    print(f"    tweets with no label ('none'): {n_none}")
    print(f"    positives per label: {allm.sum().astype(int).to_dict()}")


prep_tweet_eval("emotion", ["anger", "joy", "optimism", "sadness"])
prep_tweet_eval("irony", ["non_irony", "irony"])
prep_caves()
for pending in ("bangla", "ohsumed"):
    if not any((RAW / pending).glob("*")):
        print(f"[{pending}] raw folder is empty, not processed yet")


OHSUMED_LABELS = [f"C{i:02d}" for i in range(1, 24)]
BANGLA_LABELS = ["fear", "anger", "sadness", "disgust", "joy", "surprise"]


def prep_ohsumed():
    """Raw files: the authors' repo (data/ohsumed/{train,test}.csv), columns [File Contents, C01..C23].
    No official val split: like the authors' notebook, 20% of train becomes val
    (sklearn train_test_split, test_size=0.2, random_state=42)."""
    src = RAW / "ohsumed"
    if not (src / "train.csv").exists():
        print("[ohsumed] raw files missing, skipping")
        return
    from sklearn.model_selection import train_test_split
    raw = {s: pd.read_csv(src / f"{s}.csv") for s in ("train", "test")}
    for s, df in raw.items():
        assert list(df.columns[1:]) == OHSUMED_LABELS, f"ohsumed/{s}: unexpected columns {list(df.columns)}"
    tr, va = train_test_split(raw["train"], test_size=0.2, random_state=42)
    splits = {}
    for s, df in (("train", tr), ("val", va), ("test", raw["test"])):
        df = df.rename(columns={df.columns[0]: "text"}).reset_index(drop=True)
        df["text"] = df["text"].astype(str)
        df.insert(0, "id", [f"{s}{i}" for i in range(len(df))])
        splits[s] = df[["id", "text"] + OHSUMED_LABELS]
    save("ohsumed", splits, OHSUMED_LABELS, "multilabel")
    allm = pd.concat(splits.values())[OHSUMED_LABELS]
    print(f"    avg labels/doc: {allm.sum(axis=1).mean():.3f}  (paper: 1.66)")
    print(f"    avg words/doc: {pd.concat(splits.values())['text'].str.split().str.len().mean():.1f}")


def prep_bangla():
    """Raw files: the authors' repo (data/bangla-emotion-recognition/{train,val,test}.csv),
    columns [text_bangla, text_banglish, Label, label]; we use text_bangla and the numeric label."""
    src = RAW / "bangla"
    if not (src / "train.csv").exists():
        print("[bangla] raw files missing, skipping")
        return
    splits = {}
    for s in ("train", "val", "test"):
        df = pd.read_csv(src / f"{s}.csv", encoding="utf-8-sig")
        pairs = set(zip(df["label"], df["Label"]))
        assert pairs <= {(i, n) for i, n in enumerate(BANGLA_LABELS)}, f"bangla/{s}: unexpected labels {pairs}"
        splits[s] = pd.DataFrame({"text": df["text_bangla"].astype(str), "label": df["label"].astype(int)})
    save("bangla", splits, BANGLA_LABELS, "multiclass")
    for s, df in splits.items():
        print(f"    {s}: {df.label.value_counts().sort_index().to_dict()}")


prep_ohsumed()
prep_bangla()
