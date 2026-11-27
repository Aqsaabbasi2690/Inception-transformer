# Reproducing Inceptive Transformers (EMNLP 2025) on a single GPU

An independent reimplementation and evaluation of
[*Inceptive Transformers: Enhancing Contextual Representations through Multi-Scale Feature Learning Across Domains and Languages*](https://aclanthology.org/2025.emnlp-main.1312/)
(Shahriar, Shahriyar and Rahman, EMNLP 2025), with a gap analysis against the
[authors' code](https://github.com/asif-shahriar11/inceptive-transformer) and a small improvement (masked mean pooling).
All credit for the method goes to the paper's authors.

**Full report:** [docs/InceptiveTransformers_Report.pdf](docs/InceptiveTransformers_Report.pdf)

## What I did

- **Reimplemented** the inceptive head from the paper's description in PyTorch: parallel 1-D convolutions
  (kernels 2, 3, 5, 7) on top of a pretrained encoder, residual concatenation, self-attention, pooling, dense block.
- **Reproduced** 12 baseline/inceptive pairs on all five datasets of the paper (TweetEval irony and emotion,
  Bangla emotion, CAVES, OHSUMED): **307 training runs** on one RTX A4500 (20 GB), 3-10 seeds each, with
  paired Wilcoxon tests.
- **Compared the paper with the authors' code** (five differences) and tested four variants.
- **Found and fixed a pooling flaw**: the head averages over all 128 positions, about 80% of which are padding
  for a typical tweet. Masked mean pooling averages over real tokens only.
- Built a **Gradio demo** that compares the baseline and the inceptive model side by side and shows where
  the inceptive head attends.

## Main results

Mean over seeds. Accuracy for irony, emotion and Bangla; micro-F1 for CAVES and OHSUMED. Gains are absolute points.

| Dataset · model | Seeds | Baseline | Inceptive | Gain | Paper (base → inceptive) | Paper gain |
|---|---|---|---|---|---|---|
| Irony · BERTweet | 10 | 82.72 | 83.47 | +0.75 | 82.69 → 84.51 | +1.82 |
| Irony · RoBERTa | 10 | 70.33 | 73.38 | +3.05 | 75.15 → 77.08 | +1.93 |
| Irony · ModernBERT | 10 | 64.96 | 67.88 | +2.92 | 67.77 → 70.41 | +2.64 |
| Irony · DeBERTa-v3 | 10 | 79.45 | 81.22 | +1.77 | 77.27 → 82.02 | +4.75 |
| Emotion · BERTweet | 10 | 83.48 | 83.40 | -0.08 | 83.29 → 84.11 | +0.82 |
| Emotion · RoBERTa | 10 | 80.88 | 81.66 | +0.78 | 81.69 → 82.42 | +0.73 |
| Emotion · ModernBERT | 10 | 76.19 | 77.49 | +1.30 | 76.10 → 78.70 | +2.60 |
| Emotion · DeBERTa-v3 | 10 | 83.83 | 83.75 | -0.08 | 83.93 → 84.16 | +0.23 |
| Bangla · XLM-R | 3 | 65.68 | 66.08 | +0.40 | 65.91 → 66.53 | +0.62 |
| CAVES · RoBERTa | 10 | 71.74 | 72.21 | +0.47 | 71.11 → 72.11 | +1.00 |
| CAVES · CT-BERT | 3 | 75.24 | 75.35 | +0.11 | 74.24 → 74.86 | +0.62 |
| OHSUMED · BioBERT | 5 | 67.31 | 72.82 | +5.51 | 63.50 → 72.34 | +8.84 |
| **Mean** | | | | **+1.41** | | **+2.22** |

- The inceptive head beats its baseline in **10 of 12** setups, with about two thirds of the reported mean gain.
- The largest gain (OHSUMED, long medical abstracts) reproduces in direction, but my BioBERT baseline is
  3.8 points stronger than the paper's, so the gain shrinks from +8.84 to +5.51 points.
- The paper states its gains as relative percentages (e.g. "+13.92%" for OHSUMED = 8.84 points).

### Improvement: masked mean pooling

| Dataset · model | Seeds | Baseline | Inceptive (paper version) | + masked pooling | vs paper version |
|---|---|---|---|---|---|
| **Irony · BERTweet** | 10 | 82.72 | 83.47 | **84.27** | **+0.80 (p = 0.043)** |
| Emotion · BERTweet | 10 | 83.48 | 83.40 | 83.50 | +0.11 (p = 0.92) |
| CAVES · RoBERTa | 10 | 71.74 | 72.21 | 72.21 | +0.00 |
| OHSUMED · BioBERT | 5 | 67.31 | 72.82 | 72.84 | +0.02 |

On irony detection, masked pooling turns the paper version's non-significant gain over the baseline
(+0.75, p = 0.19) into a significant one (+1.56, p = 0.002). Elsewhere it is neutral and never significantly worse.
Three other variants (separate head learning rate, the authors' code version, [CLS] + masked pooling) did not help.

## Demo

![Gradio demo](docs/gui_screenshot.png)

```powershell
.\.venv\Scripts\python.exe app\app.py      # then open http://127.0.0.1:7860
```

The demo needs the four demo checkpoints, trained with `scripts\train_demo.ps1` (about 30 minutes).

## Repository structure

| Path | Contents |
|---|---|
| `src/models/` | baseline classifier, inception module and inceptive head |
| `src/train.py` | one training run (all flags: `--pool`, `--head_lr`, `--official`, `--amp`, ...) |
| `src/expflags.py` | experiment options shared by training and the sweep runner |
| `scripts/download_data.py`, `scripts/prepare_data.py` | download and convert the five datasets |
| `scripts/run_sweep.py` | resumable runner over datasets, models, variants and seeds |
| `src/stats_test.py`, `scripts/aggregate.py` | paired Wilcoxon tests and paper-vs-reproduction tables |
| `scripts/run_plan.ps1`, `run_experiments.ps1`, `run_followup.ps1` | the exact run plans used for the report |
| `scripts/train_demo.ps1`, `app/app.py` | demo checkpoints and the Gradio app |
| `configs/` | paper hyperparameters per dataset, model IDs |
| `paper_targets/` | the paper's Tables 2-6 as CSV, for comparison |
| `docs/` | report (PDF), demo screenshot |

## How to run

```powershell
python -m venv .venv
# install PyTorch with CUDA for your GPU first: https://pytorch.org/get-started/locally/
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts\download_data.py      # TweetEval + CAVES
# OHSUMED and Bangla: download data/ohsumed and data/bangla-emotion-recognition from the authors'
# repository into data\raw\ohsumed and data\raw\bangla, then:
.\.venv\Scripts\python.exe scripts\prepare_data.py
.\.venv\Scripts\python.exe scripts\run_sweep.py --datasets irony --models BERTweet --seeds 0 1 2
.\.venv\Scripts\python.exe scripts\run_sweep.py --datasets irony --models BERTweet --variants inceptive --pool masked
.\.venv\Scripts\python.exe -m src.stats_test      # paired Wilcoxon tests behind the report's tables
```

## Limitations

- Fewer seeds for the expensive setups (CT-BERT and Bangla: 3, OHSUMED: 5) and bf16 mixed precision for them.
- Only the paper's best channel setting per model; the ablation, channel sweep and 10-fold cross-validation
  of the paper were not reproduced.
- Some hyperparameters are not given in the paper (attention heads, head dropout, scheduler period); they are
  marked as assumptions in `configs/base.yaml` and the report.

## License

The code in this repository is released under the MIT License (see `LICENSE`). The datasets are not included and keep their own licences.

## Citation

```bibtex
@inproceedings{shahriar-etal-2025-inceptive,
  title     = {Inceptive Transformers: Enhancing Contextual Representations through Multi-Scale Feature Learning Across Domains and Languages},
  author    = {Shahriar, Asif and Shahriyar, Rifat and Rahman, M Saifur},
  booktitle = {Proceedings of the 2025 Conference on Empirical Methods in Natural Language Processing},
  pages     = {25833--25848},
  year      = {2025}
}
```

Author of this reproduction: Aqsa Abbasi.
