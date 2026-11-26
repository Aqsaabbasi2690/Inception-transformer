"""Train and evaluate ONE run.
Example: python -m src.train --dataset irony --model BERTweet --variant inceptive --channels 16 --seed 0
Improvement experiments (optional, see src/expflags.py):
  --pool masked | cls_masked   --head_lr 1e-3   --official
"""
import argparse
import json
import random
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import yaml
from transformers import AutoTokenizer

from src import expflags
from src.data import get_loaders
from src.evaluate import compute_metrics, predict
from src.models.baseline import BaselineClassifier
from src.models.inceptive import InceptiveClassifier

ROOT = Path(__file__).resolve().parent.parent
# cuDNN has a pathologically slow path for the k=2 right-padded Conv1d (~2 s/step on this setup,
# see scripts/profile_head.py). Native kernels take ~3 ms and give identical results.
torch.backends.cudnn.enabled = False


def load_yaml(p):
    return yaml.safe_load(open(p, encoding="utf-8"))


def or_default(cfg, key, default):  # base.yaml uses "TODO" for values the paper omits
    v = cfg.get(key, default)
    return default if v in ("TODO", None) else v


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--model", required=True, help="key in configs/models.yaml, e.g. BERTweet")
    ap.add_argument("--variant", choices=["baseline", "inceptive"], required=True)
    ap.add_argument("--channels", type=int, help="inception channels (default: paper's best)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--subset", type=int, help="smoke test: use N train examples")
    ap.add_argument("--amp", action="store_true", help="bf16 autocast (paper used fp32)")
    ap.add_argument("--save_ckpt", action="store_true")
    ap.add_argument("--force", action="store_true")
    expflags.add_args(ap)
    args = ap.parse_args()
    if args.variant == "baseline" and (args.official or args.pool != "mean"):
        ap.error("--official and --pool apply to the inceptive variant only")

    base = load_yaml(ROOT / "configs" / "base.yaml")
    dscfg = load_yaml(ROOT / "configs" / f"{args.dataset}.yaml")
    hf_id = load_yaml(ROOT / "configs" / "models.yaml")[args.model]["hf_id"]
    entry = {m["name"]: m for m in dscfg["models"]}.get(args.model)
    channels = args.channels or (entry["best_channels"] if entry else 16)
    task, C = dscfg["task"], dscfg["num_labels"]
    epochs = args.epochs or base["epochs"]
    # ASSUMPTIONS for values the paper omits (see base.yaml TODO fields)
    heads = or_default(base, "num_attention_heads", 8)
    attn_do = or_default(base, "attention_dropout", 0.1)
    inc_do = or_default(base, "inception_dropout", 0.3)
    kernels = tuple(base.get("inception_kernel_sizes", (2, 3, 5, 7)))
    head_kw = {"pool": args.pool}
    if args.official:
        o = expflags.OFFICIAL
        heads, kernels = o["num_heads"], o["kernel_sizes"]
        head_kw.update(bn_relu=o["bn_relu"], pad_output=o["pad_output"], final_dropout=o["final_dropout"])

    tag = f"{args.model}_{args.variant}" + (f"_c{channels}" if args.variant == "inceptive" else "")
    tag += expflags.suffix(args.pool, args.head_lr, args.official)
    if args.subset:
        tag += f"_subset{args.subset}"
    out_dir = ROOT / "outputs" / "results" / args.dataset
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / f"{tag}_seed{args.seed}.json"
    if out_json.exists() and not args.force:
        print(f"exists, skipping: {out_json.name} (use --force to rerun)")
        return

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(hf_id)
    loaders, label_names = get_loaders(args.dataset, tok, dscfg["max_len"], task,
                                       base["batch_size"], args.seed, args.subset)
    assert C == len(label_names)

    if args.variant == "baseline":
        model = BaselineClassifier(hf_id, C, base["baseline_dropout"])
    else:
        model = InceptiveClassifier(hf_id, C, channels, heads, inc_do, attn_do, base["dense_dim"],
                                    kernels, **head_kw)
    model.to(device)

    crit = nn.CrossEntropyLoss() if task == "multiclass" else nn.BCEWithLogitsLoss()
    if args.head_lr:  # E2: pretrained backbone keeps the paper's lr, the new randomly initialised head gets head_lr
        bb = [p for n, p in model.named_parameters() if n.startswith("backbone.")]
        hd = [p for n, p in model.named_parameters() if not n.startswith("backbone.")]
        groups = [{"params": bb, "lr": base["lr"]}, {"params": hd, "lr": args.head_lr}]
    else:
        groups = model.parameters()
    opt = torch.optim.AdamW(groups, lr=base["lr"], weight_decay=dscfg["weight_decay"])
    total_steps = epochs * len(loaders["train"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps)  # per-step ASSUMPTION
    select_key = "accuracy" if task == "multiclass" else "f1_micro"  # ASSUMPTION: micro-F1 for selection
    thr = base["sigmoid_threshold"]

    print(f"{args.dataset} | {tag} | seed={args.seed} | epochs={epochs} | wd={dscfg['weight_decay']} | "
          f"device={device} | selecting on val {select_key}")
    best, history = None, []
    for epoch in range(1, epochs + 1):
        model.train()
        t0, loss_sum = time.perf_counter(), 0.0
        for b in loaders["train"]:
            ids, am, y = (b["input_ids"].to(device), b["attention_mask"].to(device), b["labels"].to(device))
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=args.amp):
                logits = model(ids, am)
            loss = crit(logits.float(), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), base["grad_clip"])
            opt.step()
            sched.step()
            loss_sum += loss.item()
        vl, vy, _ = predict(model, loaders["val"], device, args.amp)
        val_m = compute_metrics(vl, vy, task, thr)
        row = {"epoch": epoch, "train_loss": loss_sum / len(loaders["train"]), "val": val_m}
        if best is None or val_m[select_key] > best["val"][select_key]:
            tl, ty, secs = predict(model, loaders["test"], device, args.amp)
            test_m = compute_metrics(tl, ty, task, thr)
            test_m["inference_time_s"] = secs
            best = {"epoch": epoch, "val": val_m, "test": test_m}
            if args.save_ckpt:
                ck = ROOT / "outputs" / "checkpoints" / args.dataset
                ck.mkdir(parents=True, exist_ok=True)
                torch.save(model.state_dict(), ck / f"{tag}_seed{args.seed}.pt")
        history.append(row)
        print(f"  ep {epoch:2d} loss={row['train_loss']:.4f} val_{select_key}={val_m[select_key]:.2f} "
              f"best_ep={best['epoch']} test_{select_key}@best={best['test'][select_key]:.2f} "
              f"({time.perf_counter() - t0:.0f}s)")

    result = {"dataset": args.dataset, "model": args.model, "variant": args.variant,
              "channels": channels if args.variant == "inceptive" else None, "hf_id": hf_id,
              "seed": args.seed, "epochs": epochs, "select_key": select_key,
              "assumptions": {"heads": heads, "attn_dropout": attn_do, "inception_dropout": inc_do},
              "experiment": {"pool": args.pool, "head_lr": args.head_lr, "official": args.official,
                             "kernel_sizes": list(kernels)},
              "best": best, "history": history}
    out_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"FINAL test {select_key} = {best['test'][select_key]:.2f} "
          f"(epoch {best['epoch']}), inference {best['test']['inference_time_s']:.2f}s -> {out_json.name}")


if __name__ == "__main__":
    main()
