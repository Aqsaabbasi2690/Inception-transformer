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