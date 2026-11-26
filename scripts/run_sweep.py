"""Run the experiment grid by calling src.train once per job. Safe to stop (Ctrl+C) and resume:
finished runs are detected by their result JSON and skipped.

Examples:
  python scripts/run_sweep.py --datasets irony emotion --dry_run
  python scripts/run_sweep.py --datasets irony --models BERTweet --seeds 0 1 2 3 4 5 6 7 8 9
  python scripts/run_sweep.py --datasets irony --models BERTweet --channels 16 32 64 128 --variants inceptive
  python scripts/run_sweep.py --datasets irony --models BERTweet --variants inceptive --pool masked
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src import expflags  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--datasets", nargs="+", required=True)
ap.add_argument("--models", nargs="*", help="default: all models listed in the dataset config")
ap.add_argument("--seeds", nargs="+", type=int, default=list(range(10)))
ap.add_argument("--variants", nargs="+", default=["baseline", "inceptive"])
ap.add_argument("--channels", nargs="+", type=int, help="default: paper's best channels per model")
ap.add_argument("--amp", action="store_true")
ap.add_argument("--dry_run", action="store_true")
expflags.add_args(ap)
args = ap.parse_args()
if (args.official or args.pool != "mean") and "baseline" in args.variants:
    ap.error("--official/--pool apply to the inceptive variant only: add --variants inceptive")
EXP_SUFFIX = expflags.suffix(args.pool, args.head_lr, args.official)
EXP_CLI = expflags.cli(args.pool, args.head_lr, args.official)


def result_path(ds, model, variant, ch, seed):
    tag = f"{model}_{variant}" + (f"_c{ch}" if variant == "inceptive" else "") + EXP_SUFFIX
    return ROOT / "outputs" / "results" / ds / f"{tag}_seed{seed}.json", tag


jobs = []
for ds in args.datasets:
    cfg = yaml.safe_load(open(ROOT / "configs" / f"{ds}.yaml", encoding="utf-8"))
    for entry in cfg["models"]:
        if args.models and entry["name"] not in args.models:
            continue
        for seed in args.seeds:  # seed outer: baseline/inceptive pairs finish together
            for variant in args.variants:
                chans = [None] if variant == "baseline" else (args.channels or [entry["best_channels"]])
                for ch in chans:
                    path, tag = result_path(ds, entry["name"], variant, ch, seed)
                    jobs.append((ds, entry["name"], variant, ch, seed, path, tag))

todo = [j for j in jobs if not j[5].exists()]
print(f"{len(jobs)} jobs in grid, {len(jobs) - len(todo)} already done, {len(todo)} to run")
if args.dry_run:
    for j in todo[:15]:
        print("  ", j[0], j[6], "seed", j[4])
    if len(todo) > 15:
        print(f"   ... and {len(todo) - 15} more")
    sys.exit(0)

failed, t_start = [], time.time()
for i, (ds, model, variant, ch, seed, path, tag) in enumerate(todo, 1):
    cmd = [sys.executable, "-m", "src.train", "--dataset", ds, "--model", model,
           "--variant", variant, "--seed", str(seed)] + EXP_CLI
    if ch:
        cmd += ["--channels", str(ch)]
    if args.amp:
        cmd += ["--amp"]
    log_dir = ROOT / "outputs" / "logs" / ds
    log_dir.mkdir(parents=True, exist_ok=True)
    log = log_dir / f"{tag}_seed{seed}.log"
    t0 = time.time()
    print(f"[{i}/{len(todo)}] {ds} {tag} seed={seed}  (elapsed {(t0 - t_start) / 3600:.2f} h)", flush=True)
    with open(log, "w", encoding="utf-8") as f:
        p = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, bufsize=1)
        for line in p.stdout:
            f.write(line)
            if line.startswith("FINAL"):
                print("    " + line.strip(), flush=True)
        p.wait()
    if p.returncode != 0:
        failed.append(tag + f"_seed{seed}")
        print(f"    FAILED (exit {p.returncode}); see {log}", flush=True)
    print(f"    took {(time.time() - t0) / 60:.1f} min", flush=True)

print(f"\nFinished. {len(todo) - len(failed)} ok, {len(failed)} failed.")
for f_ in failed:
    print("  failed:", f_)
