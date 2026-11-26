"""Inception module and Inceptive head (paper Sec. 3.2.2-3.2.6, Fig. 2).

Optional switches for the improvement / gap-analysis experiments (defaults = paper version, unchanged):
  pool          "mean"       average over all L positions incl. padding (paper + authors' code)
                "masked"     average over real tokens only (E1)
                "cls_masked" [CLS] hidden state concatenated with the masked mean (E4)
  bn_relu       False -> raw conv outputs, no BatchNorm/ReLU (authors' code, E3)
  pad_output    True  -> convolve without padding, then zero-pad the output (authors' code, E3)
  final_dropout dropout before the classifier (authors' code uses 0.3, E3)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class InceptionModule(nn.Module):
    """Parallel 1-D convs over the sequence; each branch = Conv1d -> BatchNorm -> ReLU.
    (B, L, d) -> (B, L, n_branches * channels). Length is preserved:
    k=2 uses right padding of 1 (paper), odd k use symmetric padding k//2."""

    def __init__(self, in_dim, channels, kernel_sizes=(2, 3, 5, 7), bn_relu=True, pad_output=False):
        super().__init__()
        self.kernel_sizes = tuple(kernel_sizes)
        self.bn_relu, self.pad_output = bn_relu, pad_output
        self.convs = nn.ModuleList([nn.Conv1d(in_dim, channels, k) for k in self.kernel_sizes])
        self.bns = nn.ModuleList([nn.BatchNorm1d(channels) for _ in self.kernel_sizes]) if bn_relu else None
        self.out_dim = channels * len(self.kernel_sizes)

    @staticmethod
    def _pad(k):
        return (0, k - 1) if k % 2 == 0 else (k // 2, k // 2)

    def forward(self, h):
        x = h.transpose(1, 2)  # (B, d, L)
        outs = []
        for i, (k, conv) in enumerate(zip(self.kernel_sizes, self.convs)):
            y = F.pad(conv(x), self._pad(k)) if self.pad_output else conv(F.pad(x, self._pad(k)))
            if self.bn_relu:
                y = F.relu(self.bns[i](y))
            outs.append(y)
        return torch.cat(outs, dim=1).transpose(1, 2)  # (B, L, n*c)


class InceptiveHead(nn.Module):
    """dropout -> inception -> concat with H (residual) -> multi-head self-attention
    -> mean pool over sequence -> dense block (Linear, ReLU, LayerNorm) -> classifier."""

    def __init__(self, hidden_dim, num_labels, channels, num_heads=8, dropout=0.3,
                 attn_dropout=0.1, dense_dim=512, kernel_sizes=(2, 3, 5, 7),
                 pool="mean", bn_relu=True, pad_output=False, final_dropout=0.0):
        # ASSUMPTION: num_heads=8, dropout=0.3, attn_dropout=0.1 (paper does not specify)
        super().__init__()
        assert pool in ("mean", "masked", "cls_masked"), pool
        self.pool = pool
        self.dropout = nn.Dropout(dropout)
        self.inception = InceptionModule(hidden_dim, channels, kernel_sizes, bn_relu, pad_output)
        d_r = hidden_dim + self.inception.out_dim  # e.g. 768 + 4*32 = 896 (Fig. 2)
        assert d_r % num_heads == 0, f"enriched dim {d_r} not divisible by {num_heads} heads"
        self.attn = nn.MultiheadAttention(d_r, num_heads, dropout=attn_dropout, batch_first=True)
        d_in = d_r + (hidden_dim if pool == "cls_masked" else 0)
        self.dense = nn.Sequential(nn.Linear(d_in, dense_dim), nn.ReLU(), nn.LayerNorm(dense_dim))
        self.final_dropout = nn.Dropout(final_dropout) if final_dropout > 0 else nn.Identity()
        self.classifier = nn.Linear(dense_dim, num_labels)

    def forward(self, hidden, attention_mask=None, return_attn=False):
        h = self.dropout(hidden)
        r = torch.cat([h, self.inception(h)], dim=-1)  # (B, L, d + 4c)
        # ASSUMPTION: padded tokens are masked out as attention keys
        kpm = None if attention_mask is None else (attention_mask == 0)
        a, w = self.attn(r, r, r, key_padding_mask=kpm, need_weights=return_attn,
                         average_attn_weights=True)
        if self.pool == "mean" or attention_mask is None:
            p = a.mean(dim=1)  # adaptive average pooling over the full length (paper Sec. 3.2.4)
        else:
            m = attention_mask.unsqueeze(-1).to(a.dtype)
            p = (a * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)  # mean over real tokens only
            if self.pool == "cls_masked":
                p = torch.cat([h[:, 0], p], dim=-1)
        logits = self.classifier(self.final_dropout(self.dense(p)))
        return (logits, w) if return_attn else logits
