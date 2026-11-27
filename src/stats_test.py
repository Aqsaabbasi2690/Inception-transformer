"""Paired statistics for the report: baseline vs inceptive (paper version), and each experiment vs the paper version.

Reads outputs/results/<dataset>/*.json and writes outputs/results/stats_main.csv and stats_experiments.csv.
Only runs with the same seeds are compared (paired two-sided Wilcoxon signed-rank test, as in the paper's Table 5).
Usage: python -m src.stats_test
"""
import glob
import json
from pathlib import Path

import pandas as pd
import yaml
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "outputs" / "results"
EXPERIMENTS = {"_poolmasked": "E1 masked pooling", "_hlr0.001": "E2 head lr 1e-3",
               "_official": "E3 authors' code", "_poolcls_masked": "E4 [CLS] + masked"}


def load(ds, tag):
    """seed -> test score for one configuration (exact tag, so experiment variants never mix)."""
    out = {}
    for f in glob.glob(str(RES / ds / f"{tag}_seed*.json")):
        d = json.loads(Path(f).read_text(encoding="utf-8"))
        out[d["seed"]] = d["best"]["test"][d["select_key"]]
    return out


def compare(a, b):
    """mean(a), mean(b), mean difference, wins of a, Wilcoxon p on the shared seeds."""
    seeds = sorted(set(a) & set(b))
    if not seeds:
        return None
    av, bv = [a[s] for s in seeds], [b[s] for s in seeds]
    diff = [x - y for x, y in zip(av, bv)]
    p = wilcoxon(av, bv).pvalue if len(seeds) >= 5 and any(diff) else float("nan")
    return dict(n=len(seeds), a=sum(av) / len(av), b=sum(bv) / len(bv), diff=sum(diff) / len(diff),
                wins=f"{sum(d > 0 for d in diff)}/{len(seeds)}", p=p)


main, exps = [], []
for cfg_file in sorted((ROOT / "configs").glob("*.yaml")):
    cfg = yaml.safe_load(cfg_file.read_text(encoding="utf-8"))
    if "models" not in cfg or not (RES / cfg_file.stem).is_dir():
        continue
    ds = cfg_file.stem
    for entry in cfg["models"]:
        m, c = entry["name"], entry["best_channels"]
        base, paper = load(ds, f"{m}_baseline"), load(ds, f"{m}_inceptive_c{c}")
        r = compare(paper, base)
        if r:
            main.append(dict(dataset=ds, model=m, channels=c, n=r["n"], baseline=r["b"], inceptive=r["a"],
                             gain=r["diff"], inceptive_wins=r["wins"], p=r["p"]))
        for suf, name in EXPERIMENTS.items():
            e = load(ds, f"{m}_inceptive_c{c}{suf}")
            vs_paper, vs_base = compare(e, paper), compare(e, base)
            if vs_paper:
                exps.append(dict(experiment=name, dataset=ds, model=m, n=vs_paper["n"], experiment_score=vs_paper["a"],
                                 paper_version=vs_paper["b"], vs_paper=vs_paper["diff"], wins=vs_paper["wins"],
                                 p_vs_paper=vs_paper["p"], vs_baseline=vs_base["diff"] if vs_base else float("nan"),
                                 p_vs_baseline=vs_base["p"] if vs_base else float("nan")))

pd.set_option("display.width", 200)
for name, rows in (("stats_main", main), ("stats_experiments", exps)):
    df = pd.DataFrame(rows)
    if len(df):
        print(f"\n===== {name}\n" + df.round(4).to_string(index=False))
        df.to_csv(RES / f"{name}.csv", index=False)
print(f"\nSaved to {RES}")
