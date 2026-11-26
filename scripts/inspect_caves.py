"""Inspect CAVES label format and split sizes (read-only)."""
import re
from pathlib import Path
import pandas as pd

D = Path("data/raw/caves/labelled_tweets/csv_labels")
dfs = {s: pd.read_csv(D / f"{s}.csv") for s in ["train", "val", "test", "combined"]}

for s, df in dfs.items():
    print(f"{s:9s} rows={len(df):5d}  null_text={df.text.isna().sum()}  null_labels={df.labels.isna().sum()}")

tr, va, te = (set(dfs[s].ID) for s in ("train", "val", "test"))
print("\nID overlap train/val, train/test, val/test:", len(tr & va), len(tr & te), len(va & te))
print("train+val+test == combined size:", len(tr | va | te) == len(set(dfs['combined'].ID)))

raw = dfs["combined"].labels.dropna().astype(str)
print("\nRows whose label string has a non-word character (likely multi-label):")
multi = raw[raw.str.contains(r"[^\w\-\s]")]
print(multi.head(8).tolist())
seps = pd.Series(re.findall(r"[^\w\-\s]", " ".join(raw))).value_counts()
print("\nSeparator characters found in labels:\n", seps.to_string() if len(seps) else "none")

sep = r"[,;|]"
lab_lists = raw.apply(lambda x: [t.strip() for t in re.split(sep, x) if t.strip()])
all_labels = sorted({t for l in lab_lists for t in l})
print(f"\nDistinct labels (split on , ; |): {len(all_labels)}")
print(all_labels)
print(f"Average labels per tweet: {lab_lists.apply(len).mean():.3f}  (paper: 1.16)")
print("\nLabel counts:\n", pd.Series([t for l in lab_lists for t in l]).value_counts().to_string())
print("\nText length (whitespace tokens) mean:", round(dfs['combined'].text.astype(str).str.split().str.len().mean(), 2), "(paper: 58.35 BERT tokens)")