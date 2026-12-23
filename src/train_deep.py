
import random
import time
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from deep_models import build_model


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


@torch.no_grad()
def evaluate(model, loader, device, criterion):

    model.eval()

    total_loss = 0
    labels = []
    predictions = []
    probabilities = []

    for x, lengths, y in loader:

        x, y = x.to(device), y.to(device)

        logits = model(x, lengths)
        loss = criterion(logits, y)

        total_loss += loss.item() * len(y)

        prob = torch.softmax(logits, dim=1)

        labels.extend(y.cpu().tolist())
        predictions.extend(logits.argmax(1).cpu().tolist())
        probabilities.extend(prob[:, 1].cpu().tolist())

    return {
        "loss": total_loss / len(loader.dataset),
        "accuracy": accuracy_score(labels, predictions),
        "macro_f1": f1_score(
            labels, predictions, average="macro"
        ),
        "auc": roc_auc_score(labels, probabilities)
    }


def train_model(name, train_ds, val_ds, vocab_size,
                root, embedding_weights=None,
                run_name=None, lr=0.001,
                epochs=6, batch_size=64, seed=42):

    set_seed(seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    run_name = run_name or name

    generator = torch.Generator().manual_seed(seed)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
        num_workers=0
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )

    model = build_model(name, vocab_size)

    # 为后续 Word2Vec 消融实验预留接口
    if embedding_weights is not None:
        with torch.no_grad():
            model.embedding.weight.copy_(embedding_weights)
            model.embedding.weight[0].zero_()

    model = model.to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, weight_decay=0.0001
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=1
    )

    best_f1 = -1
    wait = 0
    patience = 3
    history = []

    checkpoint = root / "checkpoints" / f"{run_name}.pt"

    print(f"\n模型：{run_name} | 设备：{device}", flush=True)

    for epoch in range(1, epochs + 1):

        start = time.perf_counter()

        model.train()

        total_loss = 0
        correct = 0

        current_lr = optimizer.param_groups[0]["lr"]

        for x, lengths, y in train_loader:

            x, y = x.to(device), y.to(device)

            optimizer.zero_grad()

            logits = model(x, lengths)
            loss = criterion(logits, y)

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(), max_norm=5.0
            )

            optimizer.step()

            total_loss += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()

        metrics = evaluate(
            model, val_loader, device, criterion
        )

        record = {
            "epoch": epoch,
            "train_loss": total_loss / len(train_ds),
            "train_accuracy": correct / len(train_ds),
            "val_loss": metrics["loss"],
            "val_accuracy": metrics["accuracy"],
            "val_macro_f1": metrics["macro_f1"],
            "val_auc": metrics["auc"],
            "lr": current_lr,
            "time_s": time.perf_counter() - start
        }

        history.append(record)

        print(
            f"Epoch {epoch}/{epochs} | "
            f"Train Loss={record['train_loss']:.4f} | "
            f"Train Acc={record['train_accuracy']:.4f} | "
            f"Val Acc={record['val_accuracy']:.4f} | "
            f"Val F1={record['val_macro_f1']:.4f} | "
            f"Time={record['time_s']:.1f}s",
            flush=True
        )

        if metrics["macro_f1"] > best_f1:
            best_f1 = metrics["macro_f1"]
            torch.save(model.state_dict(), checkpoint)
            best_epoch = epoch
            wait = 0
        else:
            wait += 1

        scheduler.step(metrics["macro_f1"])

        # 每轮保存，防止意外中断导致日志丢失
        pd.DataFrame(history).to_csv(
            root / "results" / "logs" / f"{run_name}.csv",
            index=False
        )

        if wait >= patience:
            print("触发早停。")
            break

    config = {
        "model": name,
        "run_name": run_name,
        "seed": seed,
        "embedding": (
            "random" if embedding_weights is None else "word2vec"
        ),
        "vocab_size": vocab_size,
        "embedding_dim": 100,
        "batch_size": batch_size,
        "initial_lr": lr,
        "max_epochs": epochs,
        "dropout": 0.3,
        "weight_decay": 0.0001,
        "early_stopping_patience": patience,
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_f1
    }

    with open(
        root / "configs" / f"{run_name}.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(config, f, indent=4)

    print(f"最佳验证集 F1：{best_f1:.4f}")

    return pd.DataFrame(history)
