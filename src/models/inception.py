"""Inception module and Inceptive head (paper Sec. 3.2.2-3.2.6, Fig. 2)."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class InceptionModule(nn.Module):
    """Parallel 1-D convs over the sequence; each branch = Conv1d -> BatchNorm -> ReLU.
    (B, L, d) -> (B, L, n_branches * channels). Length is preserved:
    k=2 uses right padding of 1 (paper), odd k use symmetric padding k//2."""

    def __init__(self, in_dim, channels, kernel_sizes=(2, 3, 5, 7)):
        super().__init__()
        self.kernel_sizes = tuple(kernel_sizes)
        self.convs = nn.ModuleList([nn.Conv1d(in_dim, channels, k) for k in self.kernel_sizes])
        self.bns = nn.ModuleList([nn.BatchNorm1d(channels) for _ in self.kernel_sizes])
        self.out_dim = channels * len(self.kernel_sizes)

    @staticmethod
    def _pad(k):
        return (0, k - 1) if k % 2 == 0 else (k // 2, k // 2)

    def forward(self, h):
        x = h.transpose(1, 2)  # (B, d, L)
        outs = [F.relu(bn(conv(F.pad(x, self._pad(k)))))
                for k, conv, bn in zip(self.kernel_sizes, self.convs, self.bns)]
        return torch.cat(outs, dim=1).transpose(1, 2)  # (B, L, n*c)


class InceptiveHead(nn.Module):
    """dropout -> inception -> concat with H (residual) -> multi-head self-attention
    -> mean pool over sequence -> dense block (Linear, ReLU, LayerNorm) -> classifier."""

    def __init__(self, hidden_dim, num_labels, channels, num_heads=8, dropout=0.3,
                 attn_dropout=0.1, dense_dim=512, kernel_sizes=(2, 3, 5, 7)):
        # ASSUMPTION: num_heads=8, dropout=0.3, attn_dropout=0.1 (paper does not specify)
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.inception = InceptionModule(hidden_dim, channels, kernel_sizes)
        d_r = hidden_dim + self.inception.out_dim  # e.g. 768 + 4*32 = 896 (Fig. 2)
        assert d_r % num_heads == 0, f"enriched dim {d_r} not divisible by {num_heads} heads"
        self.attn = nn.MultiheadAttention(d_r, num_heads, dropout=attn_dropout, batch_first=True)
        self.dense = nn.Sequential(nn.Linear(d_r, dense_dim), nn.ReLU(), nn.LayerNorm(dense_dim))
        self.classifier = nn.Linear(dense_dim, num_labels)

    def forward(self, hidden, attention_mask=None, return_attn=False):
        h = self.dropout(hidden)
        r = torch.cat([h, self.inception(h)], dim=-1)  # (B, L, d + 4c)
        # ASSUMPTION: padded tokens are masked out as attention keys
        kpm = None if attention_mask is None else (attention_mask == 0)
        a, w = self.attn(r, r, r, key_padding_mask=kpm, need_weights=return_attn,
                         average_attn_weights=True)
        p = a.mean(dim=1)  # adaptive average pooling over the full length (paper Sec. 3.2.4)
        logits = self.classifier(self.dense(p))
        return (logits, w) if return_attn else logits