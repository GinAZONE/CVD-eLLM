import torch
from torch.utils.data import Dataset


class TextDataset(Dataset):
    def __init__(self, original, augmented, labels):
        self.original = original
        self.augmented = augmented
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return (
            torch.tensor(self.original[idx], dtype=torch.float32).unsqueeze(0),
            torch.tensor(self.augmented[idx], dtype=torch.float32).unsqueeze(0),
            torch.tensor(self.labels[idx], dtype=torch.float32)
        )