import torch
from tqdm import tqdm
import numpy as np
from sklearn.metrics import (
    accuracy_score, recall_score, f1_score, precision_score,
    roc_auc_score, average_precision_score
)
import wandb
from config import config


def set_seed():
    torch.manual_seed(config.seed)
    torch.cuda.manual_seed_all(config.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def compute_metrics(labels, probs, preds):
    try:
        auc = roc_auc_score(labels, probs)
    except ValueError:
        auc = 0.5
    return {
        'acc': accuracy_score(labels, preds),
        'recall': recall_score(labels, preds),
        'precision': precision_score(labels, preds),
        'f1': f1_score(labels, preds),
        'auc': auc,
        'ap': average_precision_score(labels, probs)
    }


def train_epoch(model, train_loader, optimizer, criterion):
    model.train()
    total_loss = 0
    all_labels, all_probs, all_preds = [], [], []

    for batch in tqdm(train_loader, desc="Training"):
        orig_emb, para_emb, labels = batch
        orig_emb = orig_emb.to(config.device)
        para_emb = para_emb.to(config.device)
        labels = labels.to(config.device).long()

        optimizer.zero_grad()

        if config.is_ablation:
            logits = model(orig_emb, para_emb)
            loss = criterion(logits, labels)
        else:
            logits, proj_orig, proj_para = model(orig_emb, para_emb)
            loss = criterion(logits, proj_orig, proj_para, labels)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        total_loss += loss.item()
        probs = torch.softmax(logits, dim=1)[:, 1].detach().cpu().numpy()
        preds = torch.argmax(logits, dim=1).detach().cpu().numpy()
        labels = labels.detach().cpu().numpy()

        all_probs.extend(probs)
        all_preds.extend(preds)
        all_labels.extend(labels)

    metrics = compute_metrics(all_labels, all_probs, all_preds)
    metrics['loss'] = total_loss / len(train_loader)
    return metrics


def evaluate(model, val_loader, criterion):
    model.eval()
    total_loss = 0
    all_labels, all_probs, all_preds = [], [], []

    with torch.no_grad():
        for batch in tqdm(val_loader, desc="Evaluating"):
            orig_emb, para_emb, labels = batch
            orig_emb = orig_emb.to(config.device)
            para_emb = para_emb.to(config.device)
            labels = labels.to(config.device).long()

            if config.is_ablation:
                logits = model(orig_emb, para_emb)
                loss = criterion(logits, labels)
            else:
                logits, proj_orig, proj_para = model(orig_emb, para_emb)
                loss = criterion(logits, proj_orig, proj_para, labels)

            total_loss += loss.item()
            probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            labels = labels.cpu().numpy()

            all_probs.extend(probs)
            all_preds.extend(preds)
            all_labels.extend(labels)

    metrics = compute_metrics(all_labels, all_probs, all_preds)
    metrics['loss'] = total_loss / len(val_loader)
    return metrics


def train(model, train_loader, val_loader, optimizer, criterion):
    set_seed()
    if config.wandb_enabled:
        wandb.init(project=config.wandb_project, config=vars(config))

    best_auc = 0
    for epoch in range(config.num_epochs):
        print(f"\nEpoch {epoch + 1}/{config.num_epochs}")

        train_metrics = train_epoch(model, train_loader, optimizer, criterion)
        val_metrics = evaluate(model, val_loader, criterion)

        print(
            f"Train Loss: {train_metrics['loss']:.4f} | "
            f"AUC: {train_metrics['auc']:.4f} | "
            f"AP: {train_metrics['ap']:.4f} | "
            f"Acc: {train_metrics['acc']:.4f} | "
            f"Recall: {train_metrics['recall']:.4f} | "
            f"Precision: {train_metrics['precision']:.4f} | "
            f"F1: {train_metrics['f1']:.4f}"
        )
        print(
            f"Val Loss: {val_metrics['loss']:.4f} | "
            f"AUC: {val_metrics['auc']:.4f} | "
            f"AP: {val_metrics['ap']:.4f} | "
            f"Acc: {val_metrics['acc']:.4f} | "
            f"Recall: {val_metrics['recall']:.4f} | "
            f"Precision: {val_metrics['precision']:.4f} | "
            f"F1: {val_metrics['f1']:.4f}"
        )

        if config.wandb_enabled:
            wandb.log({
                "epoch": epoch + 1,
                **{f"train_{k}": v for k, v in train_metrics.items()},
                **{f"val_{k}": v for k, v in val_metrics.items()}
            })

        if val_metrics['auc'] > best_auc:
            best_auc = val_metrics['auc']
            torch.save(model.state_dict(), "best_model.pth")

    if config.wandb_enabled:
        wandb.finish()