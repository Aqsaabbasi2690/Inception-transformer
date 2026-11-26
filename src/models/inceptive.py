"""Inceptive Transformer = pretrained encoder + InceptiveHead."""
import torch.nn as nn
from transformers import AutoModel
from .inception import InceptiveHead


class InceptiveClassifier(nn.Module):
    def __init__(self, hf_id, num_labels, channels, num_heads=8, dropout=0.3,
                 attn_dropout=0.1, dense_dim=512, kernel_sizes=(2, 3, 5, 7), **head_kwargs):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(hf_id)
        self.head = InceptiveHead(self.backbone.config.hidden_size, num_labels, channels,
                                  num_heads, dropout, attn_dropout, dense_dim, kernel_sizes,
                                  **head_kwargs)

    def forward(self, input_ids, attention_mask, return_attn=False):
        h = self.backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        return self.head(h, attention_mask, return_attn)
