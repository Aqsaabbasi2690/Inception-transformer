"""Inceptive Transformers demo: baseline vs inceptive BERTweet, side by side.

Run:   python app/app.py          then open http://localhost:7860
Needs: demo checkpoints from scripts/train_demo.ps1 (outputs/checkpoints/<task>/*_seed100.pt)
"""
import html
import json
import os
import sys
import time
from pathlib import Path

import gradio as gr
import torch
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.models.baseline import BaselineClassifier  # noqa: E402
from src.models.inceptive import InceptiveClassifier  # noqa: E402

TINY = os.environ.get("INCEPTIVE_DEMO_TINY") == "1"  # offline UI test with a tiny random model
HF_ID = "prajjwal1/bert-tiny" if TINY else "vinai/bertweet-base"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TASKS = {
    "Irony detection": {"ds": "irony", "channels": 16,
                        "pretty": {"non_irony": "Not ironic", "irony": "Ironic"}},
    "Emotion recognition": {"ds": "emotion", "channels": 64,
                            "pretty": {"anger": "Anger", "joy": "Joy", "optimism": "Optimism", "sadness": "Sadness"}},
}
EXAMPLES = [
    ["Irony detection", "Work Wednesday to Sunday... #yay #not #moneytho"],
    ["Irony detection", "I just love waiting two hours at the doctor's office. Best day ever!"],
    ["Irony detection", "Had a great dinner with my family tonight."],
    ["Emotion recognition", "Can't believe they cancelled my flight again, absolutely furious!"],
    ["Emotion recognition", "Tomorrow is a new day, I know things will get better."],
    ["Emotion recognition", "Missing my grandma so much today."],
]
_cache = {}


def load_task(task):
    if task in _cache:
        return _cache[task]
    cfg = TASKS[task]
    labels = json.loads((ROOT / "data" / "processed" / cfg["ds"] / "label_names.json").read_text(encoding="utf-8"))
    tok = AutoTokenizer.from_pretrained(HF_ID)
    ck = ROOT / "outputs" / "checkpoints" / cfg["ds"]
    base = BaselineClassifier(HF_ID, len(labels), 0.3)
    inc = InceptiveClassifier(HF_ID, len(labels), cfg["channels"], 8, 0.3, 0.1, 512, (2, 3, 5, 7), pool="masked")
    for model, name in ((base, "BERTweet_baseline"), (inc, f"BERTweet_inceptive_c{cfg['channels']}_poolmasked")):
        path = ck / f"{name}_seed100.pt"
        if path.exists():
            model.load_state_dict(torch.load(path, map_location="cpu"))
        elif not TINY:
            raise FileNotFoundError(f"Missing checkpoint {path}. Run scripts\\train_demo.ps1 first.")
        model.to(DEVICE).eval()
    _cache[task] = (tok, labels, base, inc)
    return _cache[task]


def clean_token(t):
    return t.replace("@@", "").replace("Ġ", "").replace("▁", "").replace("##", "").strip() or t


def heat_html(tokens, scores):
    if not tokens:
        return ""
    hi = max(scores) or 1.0
    spans = []
    for t, s in zip(tokens, scores):
        a = 0.08 + 0.82 * (s / hi)
        spans.append(f'<span class="tok" style="background: rgba(79,70,229,{a:.2f}); color: {"#fff" if a > 0.55 else "#1e1b4b"}" '
                     f'title="attention {s:.3f}">{html.escape(t)}</span>')
    return '<div class="heat">' + "".join(spans) + "</div>"


def card(title, subtitle, label, conf, ms, accent):
    return (f'<div class="card" style="border-top: 4px solid {accent}"><div class="card-title">{title}</div>'
            f'<div class="card-sub">{subtitle}</div><div class="card-label" style="color:{accent}">{html.escape(label)}</div>'
            f'<div class="card-meta">{conf:.0%} confidence · {ms:.0f} ms</div></div>')


@torch.no_grad()
def analyse(task, text):
    text = (text or "").strip()
    if not text:
        raise gr.Error("Type a tweet or sentence first.")
    tok, labels, base, inc = load_task(task)
    pretty = [TASKS[task]["pretty"].get(l, l) for l in labels]
    enc = tok(text, truncation=True, max_length=128, padding="max_length", return_tensors="pt").to(DEVICE)
    ids, am = enc["input_ids"], enc["attention_mask"]
    t0 = time.perf_counter(); pb = torch.softmax(base(ids, am).float(), -1)[0].cpu(); tb = (time.perf_counter() - t0) * 1000
    t0 = time.perf_counter(); logits, w = inc(ids, am, return_attn=True); ti = (time.perf_counter() - t0) * 1000
    pi = torch.softmax(logits.float(), -1)[0].cpu()
    # attention each real token receives, averaged over the real query tokens
    n = int(am.sum()); recv = w[0, :n, :n].mean(0).float().cpu()
    toks = tok.convert_ids_to_tokens(ids[0, :n].tolist())
    keep = [(clean_token(t), float(s)) for t, s in zip(toks, recv) if t not in tok.all_special_tokens]
    lb, li = pretty[int(pb.argmax())], pretty[int(pi.argmax())]
    agree = lb == li
    verdict = (f'<div class="verdict {"ok" if agree else "warn"}">'
               f'{"✓ Both models agree" if agree else "⚠ The models disagree"}: '
               f'baseline says <b>{html.escape(lb)}</b>, inceptive says <b>{html.escape(li)}</b>.</div>')
    return (card("Baseline", "BERTweet · [CLS] token → linear", lb, float(pb.max()), tb, "#64748b"),
            card("Inceptive", "BERTweet + inception module + masked pooling", li, float(pi.max()), ti, "#4f46e5"),
            {p: float(v) for p, v in zip(pretty, pb)}, {p: float(v) for p, v in zip(pretty, pi)},
            verdict, heat_html([t for t, _ in keep], [s for _, s in keep]))


CSS = """
.gradio-container {max-width: 1080px !important; margin: auto;}
#hero {padding: 28px 28px 22px; border-radius: 18px; color: #fff;
       background: linear-gradient(135deg, #312e81 0%, #4f46e5 55%, #7c3aed 100%);}
#hero h1 {font-size: 28px; margin: 0 0 6px; color: #fff;}
#hero p {margin: 0; opacity: .9; font-size: 15px;}
.badges {margin-top: 14px;} .badge {display: inline-block; padding: 4px 10px; margin: 0 6px 6px 0; border-radius: 999px;
        background: rgba(255,255,255,.16); font-size: 12.5px;}
.card {background: var(--block-background-fill); border: 1px solid var(--border-color-primary); border-radius: 14px;
       padding: 16px 18px; min-height: 128px;}
.card-title {font-weight: 700; font-size: 16px;} .card-sub {font-size: 12.5px; opacity: .7; margin-bottom: 10px;}
.card-label {font-size: 26px; font-weight: 800;} .card-meta {font-size: 12.5px; opacity: .75; margin-top: 4px;}
.verdict {padding: 10px 14px; border-radius: 10px; font-size: 14px;}
.verdict.ok {background: #ecfdf5; color: #065f46;} .verdict.warn {background: #fffbeb; color: #92400e;}
.verdict b {color: inherit !important;}
.heat {display: flex; flex-wrap: wrap; gap: 5px 4px; font-size: 16px; padding: 6px 2px;}
.tok {padding: 3px 7px; border-radius: 7px;}
.section-title {font-weight: 700; font-size: 15px; margin: 4px 0;}
footer {display: none !important;}
"""

HERO = """<div id="hero"><h1>Inceptive Transformers · live demo</h1>
<p>Does a multi-scale convolution head on top of BERTweet read tweets better than the plain [CLS] token? Type a tweet and compare.</p>
<div class="badges"><span class="badge">Reproduction of Shahriar et al., EMNLP 2025</span>
<span class="badge">Kernels 2 · 3 · 5 · 7</span><span class="badge">+ masked mean pooling (my improvement)</span></div></div>"""

RESULTS_MD = """
### Key results of this reproduction
Mean over seeds; accuracy for irony/emotion/Bangla, micro-F1 for CAVES/OHSUMED (points).

| Dataset · model | Baseline | Inceptive (paper version) | Inceptive + masked pooling | Paper (base → inceptive) |
|---|---|---|---|---|
| Irony · BERTweet | 82.72 | 83.47 | **84.27** (p = 0.043 vs paper version) | 82.69 → 84.51 |
| Emotion · BERTweet | 83.48 | 83.40 | 83.50 | 83.29 → 84.11 |
| CAVES · RoBERTa | 71.74 | 72.21 | 72.21 | 71.11 → 72.11 |
| OHSUMED · BioBERT | 67.31 | 72.82 | 72.84 | 63.50 → 72.34 |
| Bangla · XLM-R | 65.68 | 66.08 | – | 65.91 → 66.53 |

**Findings.** The inceptive head beats its baseline in 10 of 12 setups (mean +1.41 points vs +2.22 in the paper).
Its biggest gain is on long medical abstracts (OHSUMED). Masked mean pooling, which ignores padding, gives a
significant extra gain on irony detection. Full details: the technical report in the repository.

*The models in this demo are single demo runs (seed 100), so their predictions can differ slightly from the averages above.*
"""

HOW_MD = """
### How the inceptive head works
1. **Encoder.** BERTweet turns every token into a 768-dimensional contextual vector.
2. **Inception module.** Four parallel 1-D convolutions (kernel sizes 2, 3, 5, 7) look at short phrases of different
   lengths, e.g. *"#not"* or *"best day ever"*.
3. **Residual concatenation.** The convolution features are joined with the original vectors.
4. **Self-attention.** A new attention layer decides which tokens matter for the task (the heatmap shows this).
5. **Masked mean pooling** *(my improvement)*. The paper averages over all 128 positions including padding;
   I average over the real tokens only.
6. **Dense block and classifier** give the final prediction.

The **baseline** classifies directly from the first ([CLS]) token, which has to summarise the whole tweet in one vector.
"""

theme = gr.themes.Soft(primary_hue="indigo", secondary_hue="violet", neutral_hue="slate",
                       font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui", "sans-serif"])

with gr.Blocks(theme=theme, css=CSS, title="Inceptive Transformers demo") as demo:
    gr.HTML(HERO)
    with gr.Tabs():
        with gr.Tab("Try it"):
            with gr.Row(equal_height=False):
                with gr.Column(scale=5):
                    task = gr.Radio(list(TASKS), value="Irony detection", label="Task")
                    text = gr.Textbox(label="Tweet or sentence", lines=4, placeholder="e.g. Work Wednesday to Sunday... #yay #not")
                    with gr.Row():
                        clear = gr.ClearButton(value="Clear")
                        go = gr.Button("Analyse", variant="primary")
                    gr.Examples(EXAMPLES, inputs=[task, text], label="Examples")
                with gr.Column(scale=7):
                    verdict = gr.HTML()
                    with gr.Row():
                        card_b = gr.HTML()
                        card_i = gr.HTML()
                    with gr.Row():
                        prob_b = gr.Label(label="Baseline: class probabilities", num_top_classes=4)
                        prob_i = gr.Label(label="Inceptive: class probabilities", num_top_classes=4)
                    gr.HTML('<div class="section-title">Where does the inceptive head look?</div>'
                            '<div style="font-size:12.5px;opacity:.7">Darker = more attention from the new self-attention layer (hover a word for its score).</div>')
                    heat = gr.HTML()
            outs = [card_b, card_i, prob_b, prob_i, verdict, heat]
            go.click(analyse, [task, text], outs)
            text.submit(analyse, [task, text], outs)
            clear.add([text] + outs)
        with gr.Tab("Results"):
            gr.Markdown(RESULTS_MD)
        with gr.Tab("How it works"):
            gr.Markdown(HOW_MD)

if __name__ == "__main__":
    demo.queue().launch(server_name="127.0.0.1", server_port=int(os.environ.get("PORT", 7860)))
