"""Aggregate outputs/results/<dataset>/*.json into paper-vs-reproduction tables.
Inceptive channel config is chosen per model by mean VALIDATION score (never by test).
Usage: python scripts/aggregate.py [--datasets irony emotion ...]
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parent.parent
RES, PT = ROOT / "outputs" / "results", ROOT / "paper_targets"
PAPER_NAME = {"irony": "Irony", "emotion": "Emotion", "bangla": "Bangla",
              "ohsumed": "OHSUMED", "caves": "CAVES"}

ap = argparse.ArgumentParser()
ap.add_argument("--datasets", nargs="*")
args = ap.parse_args()
datasets = args.datasets or [d.name for d in sorted(RES.iterdir()) if d.is_dir()]
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 50)


def paper_pairs(ds, task):
    f = PT / ("table2_multiclass.csv" if task == "multiclass" else "table3_multilabel.csv")
    df = pd.read_csv(f)
    df = df[df.dataset == PAPER_NAME[ds]].reset_index(drop=True)
    col = "accuracy" if task == "multiclass" else "f1"
    return [(df.loc[i, col], df.loc[i + 1, col], df.loc[i, "inference_time_s"],
             df.loc[i + 1, "inference_time_s"]) for i in range(0, len(df) - 1, 2)]


def paper_p(ds, model):
    df = pd.read_csv(PT / "table5_wilcoxon.csv")
    for _, r in df[df.dataset == PAPER_NAME[ds]].iterrows():
        b, m = r.baseline.lower(), model.lower()
        if b == m or (m.startswith(b) and "large" not in m):
            return r.p_value
    return np.nan


def load(ds):
    rows = []
    for f in (RES / ds).glob("*.json"):
        if "_subset" in f.name:
            continue
        r = json.loads(f.read_text(encoding="utf-8"))
        e = r.get("experiment", {})  # skip improvement experiments (E1-E4): paper version only
        if e.get("pool", "mean") != "mean" or e.get("head_lr") or e.get("official"):
            continue
        k, b = r["select_key"], r["best"]
        rows.append(dict(model=r["model"], variant=r["variant"], channels=r["channels"],
                         seed=r["seed"], test=b["test"][k], val=b["val"][k],
                         time=b["test"]["inference_time_s"], f1_macro=b["test"].get("f1_macro")))
    return pd.DataFrame(rows)


allrows = []
for ds in datasets:
    if not (RES / ds).is_dir():
        continue
    cfg = yaml.safe_load(open(ROOT / "configs" / f"{ds}.yaml", encoding="utf-8"))
    task = cfg["task"]
    df = load(ds)
    pairs = paper_pairs(ds, task)
    sweep = []
    print(f"\n===== {ds} ({task}) =====")
    for idx, entry in enumerate(cfg["models"]):
        m = entry["name"]
        sub = df[df.model == m] if len(df) else df
        base = sub[sub.variant == "baseline"].set_index("seed") if len(sub) else sub
        inc_all = sub[sub.variant == "inceptive"] if len(sub) else sub
        if len(base) == 0 or len(inc_all) == 0:
            print(f"  {m}: no complete baseline+inceptive results yet, skipping")
            continue
        for ch, g in inc_all.groupby("channels"):
            sweep.append(dict(model=m, channels=int(ch), n=len(g), test_mean=g.test.mean(),
                              test_std=g.test.std(ddof=1), val_mean=g.val.mean()))
        best_ch = inc_all.groupby("channels").val.mean().idxmax()  # selection on validation
        inc = inc_all[inc_all.channels == best_ch].set_index("seed")
        seeds = sorted(set(base.index) & set(inc.index))
        bv, iv = base.loc[seeds, "test"].values, inc.loc[seeds, "test"].values
        try:
            p = wilcoxon(iv, bv, alternative="two-sided").pvalue
        except ValueError:
            p = np.nan
        tb, ti = base.loc[seeds, "time"].mean(), inc.loc[seeds, "time"].mean()
        pb, pi, ptb, pti = pairs[idx] if idx < len(pairs) else (np.nan,) * 4
        allrows.append(dict(
            dataset=ds, model=m, n=len(seeds), inc_ch=int(best_ch),
            base=f"{bv.mean():.2f}±{bv.std(ddof=1):.2f}", paper_base=pb,
            inc=f"{iv.mean():.2f}±{iv.std(ddof=1):.2f}", paper_inc=pi,
            gain_rel_pct=100 * (iv.mean() - bv.mean()) / bv.mean(),
            paper_gain_pct=100 * (pi - pb) / pb, wins=f"{int((iv > bv).sum())}/{len(seeds)}",
            p=p, paper_p=paper_p(ds, m),
            overhead_pct=100 * (ti - tb) / tb, paper_overhead_pct=100 * (pti - ptb) / ptb))
    out = pd.DataFrame([r for r in allrows if r["dataset"] == ds])
    if len(out):
        print(out.drop(columns="dataset").round(4).to_string(index=False))
        out.to_csv(RES / f"summary_{ds}.csv", index=False)
    if sweep:
        print("\n  channel sweep (test shown for information only; chosen by val):")
        print(pd.DataFrame(sweep).round(2).to_string(index=False))

if allrows:
    pd.DataFrame(allrows).to_csv(RES / "summary_all.csv", index=False)
    print("\nSaved outputs/results/summary_<dataset>.csv and summary_all.csv")