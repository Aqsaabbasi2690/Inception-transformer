"""Download the datasets that can be fetched automatically (TweetEval emotion/irony, CAVES)."""
import subprocess
from pathlib import Path
from datasets import load_dataset

RAW = Path(__file__).resolve().parent.parent / "data" / "raw"
EXPECTED = {  # Paper Table 7 totals (train+val+test)
    "emotion": 5052,
    "irony": 4601,
}


def tweet_eval(name):
    out = RAW / name
    out.mkdir(parents=True, exist_ok=True)
    try:
        ds = load_dataset("cardiffnlp/tweet_eval", name)
    except Exception as e:
        print(f"  primary load failed ({type(e).__name__}: {e}); trying 'tweet_eval'")
        ds = load_dataset("tweet_eval", name)
    total = 0
    for split in ds:
        df = ds[split].to_pandas()
        df.to_csv(out / f"{split}.csv", index=False)
        total += len(df)
        print(f"  {name}/{split}: {len(df)} rows, columns={list(df.columns)}")
    status = "OK" if total == EXPECTED[name] else "MISMATCH"
    print(f"  {name} total {total} (paper: {EXPECTED[name]}) -> {status}")


def caves():
    dest = RAW / "caves"
    if (dest / ".git").exists():
        print("  caves already cloned, skipping")
    else:
        subprocess.run(["git", "clone", "--depth", "1",
                        "https://github.com/sohampoddar26/caves-data", str(dest)], check=True)
    print("  caves top-level files:", sorted(p.name for p in dest.iterdir() if p.name != ".git"))


for n in ("emotion", "irony"):
    print(f"[tweet_eval/{n}]")
    tweet_eval(n)
print("[caves]")
caves()
print("\nDone. Bangla and OHSUMED must be downloaded manually (see instructions).")