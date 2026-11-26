"""Optional experiment flags shared by src/train.py and scripts/run_sweep.py.
With all defaults the result-file name and the model are exactly the original paper version."""

OFFICIAL = {"kernel_sizes": (2, 3, 5), "bn_relu": False, "pad_output": True,
            "num_heads": 4, "final_dropout": 0.3}  # authors' notebook (irony_inceptive_BERTweet_16)


def add_args(ap):
    ap.add_argument("--pool", choices=["mean", "masked", "cls_masked"], default="mean",
                    help="E1/E4: pooling over the attention output (default: paper)")
    ap.add_argument("--head_lr", type=float, help="E2: separate learning rate for the new head")
    ap.add_argument("--official", action="store_true",
                    help="E3: authors' code version (3 kernels, no BN/ReLU, 4 heads, final dropout)")


def suffix(pool="mean", head_lr=None, official=False):
    s = ""
    if official:
        s += "_official"
    if pool != "mean":
        s += f"_pool{pool}"
    if head_lr:
        s += f"_hlr{head_lr:g}"
    return s


def cli(pool="mean", head_lr=None, official=False):
    a = []
    if official:
        a += ["--official"]
    if pool != "mean":
        a += ["--pool", pool]
    if head_lr:
        a += ["--head_lr", f"{head_lr:g}"]
    return a
