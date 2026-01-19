import pandas as pd
from torch.utils.data import Dataset
import torch


FEATURES = [
    "log_return",
    "volume",
    "sentiment_mean",
    "sentiment_count"
]


class stock_sentiment_Dataset(Dataset):
    def __init__(self, data):
        self.samples = data


    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        obs = self.samples[idx]

        x = obs.values
        x = x[:-1,:]
        y = obs[["log_return"]].values[-1]

        return (
            torch.tensor(x, dtype=torch.float32),
            torch.tensor(y, dtype=torch.float32)
        )

    def get_col_no(self):
        output = 0 if len(self.samples) == 0 else self.samples[0].shape[1]
        return output