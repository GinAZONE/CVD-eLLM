import os
import torch
import numpy as np
from config import Config
from torch.utils.data import Dataset, DataLoader, Subset
from data_preprocessing import load_and_preprocess_data
from sklearn.model_selection import train_test_split
from model import get_model, HybridLoss
from trainer import train, evaluate
from dataset import TextDataset


SEED = Config.seed
torch.manual_seed(SEED)
np.random.seed(SEED)

def print_label_distribution(labels, dataset_name):
    positive_count = np.sum(labels == 1)
    negative_count = np.sum(labels == 0)
    total_count = len(labels)
    positive_ratio = positive_count / total_count
    negative_ratio = negative_count / total_count
    print(f"{dataset_name} pos_count: {positive_count}, neg_count: {negative_count}")
    print(f"{dataset_name} pos_ratio: {positive_ratio:.2f}, neg_ratio: {negative_ratio:.2f}")


def main():
    orig_vecs, aug_vecs, labels = load_and_preprocess_data(Config.data_path, Config.bert_path, Config.max_length, Config.encoding_ori_data_path, Config.encoding_aug_data_path)
    full_dataset = TextDataset(orig_vecs, aug_vecs, labels)

    indices = np.arange(len(labels))
    train_idx, temp_idx = train_test_split(
        indices, test_size=1-Config.train_ratio
    )
    val_idx, test_idx = train_test_split(
        temp_idx, test_size=Config.test_ratio/(Config.test_ratio+Config.val_ratio)
    )

    train_loader = DataLoader(Subset(full_dataset, train_idx),
                            batch_size=Config.batch_size, shuffle=True)
    val_loader = DataLoader(Subset(full_dataset, val_idx),
                            batch_size=Config.batch_size)
    test_loader = DataLoader(Subset(full_dataset, test_idx),
                            batch_size=Config.batch_size)

    model = get_model(Config.model_type).to(Config.device)
    criterion = HybridLoss().to(Config.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=Config.learning_rate, weight_decay=Config.weight_decay)

    train(model, train_loader, val_loader, optimizer, criterion)

    model.load_state_dict(torch.load("best_model.pth"))
    test_metrics = evaluate(model, test_loader, criterion)

    print("\nFinal Test Results:")
    print(f"Loss: {test_metrics['loss']:.4f} | Precision: {test_metrics['precision']:.4f}")
    print(f"Acc: {test_metrics['acc']:.4f} | Recall: {test_metrics['recall']:.4f} | F1: {test_metrics['f1']:.4f}")
    print(f"AUC: {test_metrics['auc']:.4f} | AP: {test_metrics['ap']:.4f}")


if __name__ == "__main__":
    main()