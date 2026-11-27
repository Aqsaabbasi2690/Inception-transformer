"""Generate configs/*.yaml and paper_targets/*.csv for the Inceptive Transformer reimplementation."""
import csv
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parent.parent
CFG, TGT = ROOT / "configs", ROOT / "paper_targets"
CFG.mkdir(exist_ok=True)
TGT.mkdir(exist_ok=True)


def dump_yaml(name, obj):
    with open(CFG / name, "w", encoding="utf-8") as f:
        yaml.safe_dump(obj, f, sort_keys=False, default_flow_style=False, allow_unicode=True)


def dump_csv(name, header, rows):
    with open(TGT / name, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


# ---------------------------------------------------------------- configs
dump_yaml("base.yaml", {
    "source": "Paper Table 1 and Section 4.2",
    "batch_size": 32,
    "epochs": 12,
    "lr": 1e-5,
    "weight_decay": 1e-3,
    "grad_clip": 1.0,
    "optimizer": "adamw",
    "scheduler": "cosine",
    "sigmoid_threshold": 0.5,
    "baseline_dropout": 0.3,          # Appendix A
    "n_runs": 10,
    "seeds": list(range(10)),
    "inception_kernel_sizes": [2, 3, 5, 7],   # Section 3.2.2
    "dense_dim": 512,                          # Fig. 2
    # --- not specified in the paper: assumptions used in this study ---
    "num_attention_heads": 8,         # assumption: not stated in the paper
    "attention_dropout": 0.1,         # assumption: not stated in the paper
    "inception_dropout": 0.3,         # as in the authors' notebooks
    "warmup_steps": 0,                 # no warmup (not stated in the paper)
})

# The paper does not give checkpoint names; these base-size (768-d, Fig. 2) checkpoints were used.
dump_yaml("models.yaml", {
    "BERTweet":      {"hf_id": "vinai/bertweet-base", "status": "used in this study"},
    "RoBERTa":       {"hf_id": "roberta-base", "status": "used in this study"},
    "DeBERTa-v3":    {"hf_id": "microsoft/deberta-v3-base", "status": "used in this study"},
    "ModernBERT":    {"hf_id": "answerdotai/ModernBERT-base", "status": "used in this study"},
    "BioBERT":       {"hf_id": "dmis-lab/biobert-v1.1", "status": "used in this study"},
    "BioBERT-Large": {"hf_id": "dmis-lab/biobert-large-cased-v1.1", "status": "not run (compute)"},
    "CT-BERT":       {"hf_id": "digitalepidemiologylab/covid-twitter-bert-v2", "status": "used in this study"},
    "BanglaBERT":    {"hf_id": "csebuetnlp/banglabert", "status": "not run (compute)"},
    "XLM-R":         {"hf_id": "xlm-roberta-base", "status": "used in this study"},
})

# channels = best inception output channels per model (from Tables 2 and 3)
def ds(task, n, max_len, wd, source, models):
    return {"source": source, "task": task, "num_labels": n, "max_len": max_len,
            "weight_decay": wd,
            "models": [{"name": m, "best_channels": c} for m, c in models]}

dump_yaml("irony.yaml", ds("multiclass", 2, 128, 1e-3, "Table 2",
          [("BERTweet", 16), ("RoBERTa", 32), ("ModernBERT", 32), ("DeBERTa-v3", 16)]))
dump_yaml("emotion.yaml", ds("multiclass", 4, 128, 1e-3, "Table 2",
          [("BERTweet", 64), ("RoBERTa", 16), ("ModernBERT", 16), ("DeBERTa-v3", 16)]))
dump_yaml("bangla.yaml", ds("multiclass", 6, 128, 1e-3, "Table 2",
          [("BanglaBERT", 16), ("XLM-R", 16)]))
dump_yaml("ohsumed.yaml", ds("multilabel", 23, 512, 1e-4, "Table 3",
          [("BioBERT", 128), ("BioBERT-Large", 128), ("RoBERTa", 128),
           ("ModernBERT", 128), ("DeBERTa-v3", 128)]))
dump_yaml("caves.yaml", ds("multilabel", 11, 128, 1e-4, "Table 3",
          [("CT-BERT", 16), ("BioBERT-Large", 16), ("RoBERTa", 32),
           ("ModernBERT", 32), ("DeBERTa-v3", 32)]))

# ---------------------------------------------------------- paper targets
dump_csv("table2_multiclass.csv", ["dataset", "model", "accuracy", "inference_time_s"], [
    ("Irony", "BERTweet", 82.69, 1.59), ("Irony", "iBERTweet-16", 84.51, 1.62),
    ("Irony", "RoBERTa", 75.15, 1.60), ("Irony", "iRoBERTa-32", 77.08, 1.68),
    ("Irony", "ModernBERT", 67.77, 1.85), ("Irony", "iMB-32", 70.41, 1.93),
    ("Irony", "DeBERTa v3", 77.27, 1.89), ("Irony", "iDBv3-16", 82.02, 1.96),
    ("Emotion", "BERTweet", 83.29, 2.83), ("Emotion", "iBERTweet-64", 84.11, 2.93),
    ("Emotion", "RoBERTa", 81.69, 2.88), ("Emotion", "iRoBERTa-16", 82.42, 3.00),
    ("Emotion", "ModernBERT", 76.10, 3.41), ("Emotion", "iMB-16", 78.70, 3.47),
    ("Emotion", "DeBERTa v3", 83.93, 3.40), ("Emotion", "iDBv3-16", 84.16, 3.55),
    ("Bangla", "BanglaBERT", 69.98, 15.65), ("Bangla", "iBanglaBERT-16", 70.74, 16.62),
    ("Bangla", "XLM-RoBERTa", 65.91, 15.42), ("Bangla", "iXLMR-16", 66.53, 15.77),
])

dump_csv("table3_multilabel.csv", ["dataset", "model", "f1", "inference_time_s"], [
    ("OHSUMED", "BioBERT", 63.50, 53.88), ("OHSUMED", "iBioBERT-128", 72.34, 58.74),
    ("OHSUMED", "BioBERT-Large", 73.12, 154.00), ("OHSUMED", "iBioBERT-Large-128", 74.77, 158.01),
    ("OHSUMED", "RoBERTa", 61.53, 67.42), ("OHSUMED", "iRoBERTa-128", 65.44, 74.44),
    ("OHSUMED", "ModernBERT", 56.71, 72.95), ("OHSUMED", "iMB-128", 64.07, 77.17),
    ("OHSUMED", "DeBERTa v3", 55.47, 83.27), ("OHSUMED", "iDBv3-128", 60.98, 87.57),
    ("CAVES", "CT-BERT", 74.24, 10.27), ("CAVES", "iCTBERT-16", 74.86, 10.56),
    ("CAVES", "BioBERT-Large", 71.00, 10.75), ("CAVES", "iBioBERT-Large-16", 72.32, 11.02),
    ("CAVES", "RoBERTa", 71.11, 4.67), ("CAVES", "iRoBERTa-32", 72.11, 4.78),
    ("CAVES", "ModernBERT", 63.31, 5.01), ("CAVES", "iMB-32", 66.63, 5.09),
    ("CAVES", "DeBERTa v3", 69.05, 5.05), ("CAVES", "iDBv3-32", 71.66, 5.12),
])

dump_csv("table4_cv.csv",
         ["dataset", "baseline_mean", "baseline_std", "inceptive_mean", "inceptive_std"], [
    ("Emotion", 80.80, 1.27, 81.38, 1.19), ("Irony", 77.49, 1.20, 78.10, 1.27),
    ("OHSUMED", 65.06, 1.35, 72.57, 0.62), ("CAVES", 71.88, 0.94, 72.86, 0.88),
])

dump_csv("table5_wilcoxon.csv", ["dataset", "baseline", "inceptive", "gain_pct", "p_value"], [
    ("Emotion", "BERTweet", "iBT-64", 0.98, 0.00195), ("Emotion", "ModernBERT", "iMB-16", 3.42, 0.00195),
    ("Irony", "BERTweet", "iBT-16", 2.20, 0.00585), ("Irony", "ModernBERT", "iMB-16", 4.33, 0.00195),
    ("Irony", "DeBERTa", "iDB-16", 6.14, 0.00195), ("OHSUMED", "BioBERT", "iBB-128", 13.92, 0.00195),
    ("OHSUMED", "ModernBERT", "iMB-128", 12.98, 0.00195), ("OHSUMED", "DeBERTa", "iDB-128", 9.93, 0.00195),
    ("CAVES", "RoBERTa", "iRoB-32", 1.41, 0.00195), ("CAVES", "ModernBERT", "iMB-32", 5.24, 0.00195),
    ("CAVES", "DeBERTa", "iDB-32", 3.78, 0.00195), ("Bangla", "XLM-R", "iXLM-16", 0.94, 0.00195),
])

dump_csv("table6_ablation.csv",
         ["model_dataset", "full", "k2", "k3", "k5", "k7", "no_conv", "no_attn", "no_dense"], [
    ("iBT Emotion", 84.11, 83.82, 83.63, 83.06, 83.79, 83.27, 83.63, 83.51),
    ("iBT Irony", 84.51, 83.80, 83.42, 83.24, 83.85, 82.61, 82.61, 82.48),
    ("iBB OHSUMED", 72.34, 70.09, 69.93, 71.11, 69.73, 67.27, 71.54, 69.00),
    ("iRoB CAVES", 72.11, 71.98, 71.68, 71.97, 71.49, 71.50, 71.31, 71.38),
])

(TGT / "README.md").write_text(
    "# Paper targets\n\n"
    "Numbers copied from Inceptive Transformers (EMNLP 2025), Tables 2-6.\n"
    "- Every number is the mean of 10 runs on the test set.\n"
    "- 10-fold CV (Table 4) skips the Bangla dataset.\n"
    "- Use these only to compare against your own results.\n",
    encoding="utf-8")

print("Wrote:", *sorted(p.name for p in list(CFG.iterdir()) + list(TGT.iterdir())), sep="\n  ")