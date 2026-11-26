"""Load processed datasets and tokenize (fixed-length padding, as in the paper's L=128/512)."""
import json
from pathlib import Path
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

PROCESSED = Path(__file__).resolve().parent.parent / "data" / "processed"


class TextDataset(Dataset):
    def __init__(self, df, tokenizer, max_len, task, label_cols):
        enc = tokenizer(df["text"].astype(str).tolist(), padding="max_length",
                        truncation=True, max_length=max_len, return_tensors="pt")
        self.input_ids, self.attention_mask = enc["input_ids"], enc["attention_mask"]
        if task == "multiclass":
            self.labels = torch.tensor(df["label"].values, dtype=torch.long)
        else:
            self.labels = torch.tensor(df[label_cols].values, dtype=torch.float32)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return {"input_ids": self.input_ids[i], "attention_mask": self.attention_mask[i],
                "labels": self.labels[i]}


def get_loaders(dataset, tokenizer, max_len, task, batch_size, seed, subset=None):
    d = PROCESSED / dataset
    label_names = json.loads((d / "label_names.json").read_text(encoding="utf-8"))
    loaders = {}
    for split in ("train", "val", "test"):
        df = pd.read_csv(d / f"{split}.csv")
        if subset and split == "train":
            df = df.sample(n=min(subset, len(df)), random_state=0)
        if subset and split != "train":
            df = df.head(max(subset // 2, 64))
        ds = TextDataset(df, tokenizer, max_len, task, label_names)
        g = torch.Generator().manual_seed(seed)
        loaders[split] = DataLoader(ds, batch_size=batch_size, shuffle=(split == "train"),
                                    generator=g, num_workers=0)
    return loaders, label_names