"""Baseline: pretrained encoder -> [CLS] hidden state -> dropout(0.3) -> linear (paper Appendix A)."""
import torch.nn as nn
from transformers import AutoModel


class BaselineClassifier(nn.Module):
    def __init__(self, hf_id, num_labels, dropout=0.3):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(hf_id)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(self.backbone.config.hidden_size, num_labels)

    def forward(self, input_ids, attention_mask):
        h = self.backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        return self.classifier(self.dropout(h[:, 0]))  # first token = [CLS] / <s>