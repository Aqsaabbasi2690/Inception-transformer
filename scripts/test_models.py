"""Sanity-check model shapes against paper Fig. 2. Optional arg: a HF model id for an end-to-end GPU test."""
import sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.models.inception import InceptionModule, InceptiveHead

B, L, D, C = 2, 128, 768, 4
h = torch.randn(B, L, D)

out = InceptionModule(D, 32)(h)
print("inception out:", tuple(out.shape), "(Fig. 2: B x L x 128)")
assert out.shape == (B, L, 128)

head = InceptiveHead(D, C, channels=32, num_heads=8).eval()
mask = torch.ones(B, L, dtype=torch.long)
mask[:, 64:] = 0
logits, attn = head(h, mask, return_attn=True)
print("enriched dim R:", D + 4 * 32, "(Fig. 2: 896)")
print("logits:", tuple(logits.shape), " attention:", tuple(attn.shape))
assert logits.shape == (B, C) and attn.shape == (B, L, L)
assert torch.isfinite(logits).all() and torch.isfinite(attn).all()

for c in (16, 32, 64, 128):
    n = sum(p.numel() for p in InceptiveHead(D, C, c).parameters())
    print(f"head params, channels={c:3d}: {n/1e6:.2f}M")
print("Shape tests OK.")

if len(sys.argv) > 1:
    from transformers import AutoTokenizer
    from src.models.baseline import BaselineClassifier
    from src.models.inceptive import InceptiveClassifier
    hf = sys.argv[1]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(hf)
    enc = tok(["work Wednesday-Sunday... #yay #not #moneytho", "so happy today"],
              padding="max_length", truncation=True, max_length=128, return_tensors="pt")
    ids, am = enc["input_ids"].to(dev), enc["attention_mask"].to(dev)
    for cls, kw in [(BaselineClassifier, {}), (InceptiveClassifier, {"channels": 16})]:
        model = cls(hf, C, **kw).to(dev).eval()
        with torch.no_grad():
            lg = model(ids, am)
        n = sum(p.numel() for p in model.parameters())
        print(f"{cls.__name__:20s} logits={tuple(lg.shape)} params={n/1e6:.1f}M device={dev}")