"""Prediction (with inference timing) and metrics. All scores are returned in percent."""
import time
import numpy as np
import torch
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             precision_score, recall_score, roc_auc_score)


@torch.no_grad()
def predict(model, loader, device, amp=False):
    model.eval()
    logits, labels = [], []
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for b in loader:
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
            out = model(b["input_ids"].to(device), b["attention_mask"].to(device))
        logits.append(out.float().cpu())
        labels.append(b["labels"])
    if device.type == "cuda":
        torch.cuda.synchronize()
    return torch.cat(logits), torch.cat(labels), time.perf_counter() - t0


def compute_metrics(logits, y, task, thr=0.5):
    y = y.numpy()
    m = {}
    if task == "multiclass":
        probs = torch.softmax(logits.double(), dim=-1).numpy()
        pred = probs.argmax(1)
        m["accuracy"] = accuracy_score(y, pred)
        m["precision_macro"] = precision_score(y, pred, average="macro", zero_division=0)
        m["recall_macro"] = recall_score(y, pred, average="macro", zero_division=0)
        m["f1_macro"] = f1_score(y, pred, average="macro", zero_division=0)
        m["f1_weighted"] = f1_score(y, pred, average="weighted", zero_division=0)
        try:
            m["auc_roc"] = (roc_auc_score(y, probs[:, 1]) if probs.shape[1] == 2
                            else roc_auc_score(y, probs, multi_class="ovr", average="macro"))
        except ValueError:
            m["auc_roc"] = float("nan")
    else:
        probs = torch.sigmoid(logits.double()).numpy()
        pred = (probs >= thr).astype(int)
        y = y.astype(int)
        m["f1_micro"] = f1_score(y, pred, average="micro", zero_division=0)
        m["f1_macro"] = f1_score(y, pred, average="macro", zero_division=0)
        m["precision_micro"] = precision_score(y, pred, average="micro", zero_division=0)
        m["recall_micro"] = recall_score(y, pred, average="micro", zero_division=0)
        has_pos = y.sum(0) > 0
        m["aupr_macro"] = average_precision_score(y[:, has_pos], probs[:, has_pos], average="macro")
    return {k: float(v) * 100 for k, v in m.items()}