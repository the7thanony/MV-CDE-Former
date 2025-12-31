import os
import random
import math
import shutil
import logging
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report, f1_score, accuracy_score, balanced_accuracy_score

import matplotlib.pyplot as plt
import seaborn as sns

from src.data.PyTorch_dataset_collate import AlzheimerDataset, collate_fn
from src.models.alzheimer_model import AlzheimerPredictor

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def compute_class_weights(dataset):
    labels = [s["target_diag"] for s in dataset.samples]
    counts = np.bincount(np.array(labels, dtype=np.int64))
    counts = counts.astype(np.float32)
    counts[counts == 0] = 1.0
    weights = 1.0 / counts
    return torch.tensor(weights, dtype=torch.float32)


def equal_horizon_test_split(dataset, horizons=(6, 12, 24), test_ratio=0.10, seed=42, min_train_per_h=1):
    rng = np.random.default_rng(seed)
    N = len(dataset)
    desired_test_total = int(round(test_ratio * N))
    h2idx = {h: [] for h in horizons}

    for i, s in enumerate(dataset.samples):
        h = int(s["horizon"])
        if h in h2idx:
            h2idx[h].append(i)

    for h in horizons:
        rng.shuffle(h2idx[h])

    caps = {h: max(0, len(h2idx[h]) - min_train_per_h) for h in horizons}
    equal_target = min(
        desired_test_total // len(horizons),
        *[caps[h] for h in horizons]
    )

    test_counts = {h: equal_target for h in horizons}

    test_idx = []
    train_idx = []
    for h in horizons:
        take = test_counts[h]
        test_idx.extend(h2idx[h][:take])
        train_idx.extend(h2idx[h][take:])

    covered = set(idx for lst in h2idx.values() for idx in lst)
    others = [i for i in range(N) if i not in covered]
    train_idx.extend(others)

    print(f"[SPLIT] Test per-horizon counts: {test_counts} (Total Test: {len(test_idx)})")
    return np.array(train_idx), np.array(test_idx)

def train_one_epoch(model, loader, optimizer, criterion, device, scaler, clip_grad_norm=1.0):
    model.train()
    running_loss = 0.0
    all_preds = []
    all_targets = []
    total = 0

    horizon_sum_loss = {6: 0.0, 12: 0.0, 24: 0.0}
    horizon_count = {6: 0, 12: 0, 24: 0}
    horizon_correct = {6: 0, 12: 0, 24: 0}

    weights = None
    if isinstance(criterion, nn.CrossEntropyLoss) and criterion.weight is not None:
        weights = criterion.weight.to(device)

    pbar = tqdm(loader, desc="Train", leave=False)
    for batch in pbar:
        imgs = batch["imgs"].to(device)          
        months = batch["months"].to(device)
        mask = batch["mask"].to(device)
        horizon = batch["horizon"].to(device)
        targets = batch["target_diag"].to(device) - 1  

        optimizer.zero_grad()
        with torch.cuda.amp.autocast(enabled=(scaler is not None)):
            outputs = model(imgs, months, mask, horizon)  
            # compute per-sample loss
            if weights is not None:
                losses = F.cross_entropy(outputs, targets, weight=weights, reduction='none')
            else:
                losses = F.cross_entropy(outputs, targets, reduction='none')
            loss = losses.mean()

        if scaler is not None:
            scaler.scale(loss).backward()
            if clip_grad_norm > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if clip_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad_norm)
            optimizer.step()

        bs = imgs.size(0)
        running_loss += loss.item() * bs
        _, preds = outputs.max(1)
        all_preds.extend(preds.detach().cpu().numpy())
        all_targets.extend(targets.detach().cpu().numpy())
        total += bs

        losses_cpu = losses.detach().cpu().numpy()
        preds_cpu = preds.detach().cpu().numpy()
        targets_cpu = targets.detach().cpu().numpy()
        horizon_cpu = horizon.detach().cpu().numpy()
        for l_val, p_val, t_val, h_val in zip(losses_cpu, preds_cpu, targets_cpu, horizon_cpu):
            h_int = int(h_val)
            if h_int in horizon_sum_loss:
                horizon_sum_loss[h_int] += float(l_val)
                horizon_count[h_int] += 1
                if int(p_val) == int(t_val):
                    horizon_correct[h_int] += 1

        pbar.set_postfix(loss=loss.item())

    avg_loss = running_loss / max(1, total)
    acc = accuracy_score(all_targets, all_preds) if len(all_targets) else 0.0
    f1 = f1_score(all_targets, all_preds, average='macro') if len(all_targets) else 0.0
    bal_acc = balanced_accuracy_score(all_targets, all_preds) if len(all_targets) else 0.0

    per_horizon_loss_avg = {}
    per_horizon_acc = {}
    for h in (6, 12, 24):
        if horizon_count[h] > 0:
            per_horizon_loss_avg[h] = horizon_sum_loss[h] / horizon_count[h]
            per_horizon_acc[h] = horizon_correct[h] / horizon_count[h]
        else:
            per_horizon_loss_avg[h] = 0.0
            per_horizon_acc[h] = 0.0

    return avg_loss, acc, f1, bal_acc, per_horizon_loss_avg, per_horizon_acc


def validate_one_epoch(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    all_preds = []
    all_targets = []
    all_horizons = []

    horizon_sum_loss = {6: 0.0, 12: 0.0, 24: 0.0}
    horizon_count = {6: 0, 12: 0, 24: 0}
    horizon_correct = {6: 0, 12: 0, 24: 0}

    horizon_stats = {6: {"correct": 0, "total": 0},
                     12: {"correct": 0, "total": 0},
                     24: {"correct": 0, "total": 0}}

    total = 0
    weights = None
    if isinstance(criterion, nn.CrossEntropyLoss) and criterion.weight is not None:
        weights = criterion.weight.to(device)

    with torch.no_grad():
        pbar = tqdm(loader, desc="Test", leave=False)
        for batch in pbar:
            imgs = batch["imgs"].to(device)
            months = batch["months"].to(device)
            mask = batch["mask"].to(device)
            horizon = batch["horizon"].to(device)
            targets = batch["target_diag"].to(device) - 1

            outputs = model(imgs, months, mask, horizon)
            # per-sample losses
            if weights is not None:
                losses = F.cross_entropy(outputs, targets, weight=weights, reduction='none')
            else:
                losses = F.cross_entropy(outputs, targets, reduction='none')
            loss = losses.mean()

            bs = imgs.size(0)
            running_loss += loss.item() * bs
            _, preds = outputs.max(1)

            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())
            all_horizons.extend(horizon.cpu().numpy())

            total += bs

            losses_cpu = losses.detach().cpu().numpy()
            preds_cpu = preds.detach().cpu().numpy()
            targets_cpu = targets.detach().cpu().numpy()
            horizon_cpu = horizon.detach().cpu().numpy()

            for l_val, p_val, t_val, h_val in zip(losses_cpu, preds_cpu, targets_cpu, horizon_cpu):
                h_int = int(h_val)
                if h_int in horizon_sum_loss:
                    horizon_sum_loss[h_int] += float(l_val)
                    horizon_count[h_int] += 1
                    horizon_stats[h_int]["total"] += 1
                    if int(p_val) == int(t_val):
                        horizon_correct[h_int] += 1
                        horizon_stats[h_int]["correct"] += 1

    avg_loss = running_loss / max(1, total)
    acc = accuracy_score(all_targets, all_preds) if len(all_targets) else 0.0
    f1 = f1_score(all_targets, all_preds, average='macro') if len(all_targets) else 0.0
    bal_acc = balanced_accuracy_score(all_targets, all_preds) if len(all_targets) else 0.0

    per_horizon_loss_avg = {}
    per_horizon_acc = {}
    for h in (6, 12, 24):
        if horizon_count[h] > 0:
            per_horizon_loss_avg[h] = horizon_sum_loss[h] / horizon_count[h]
            per_horizon_acc[h] = horizon_correct[h] / horizon_count[h]
        else:
            per_horizon_loss_avg[h] = 0.0
            per_horizon_acc[h] = 0.0

    return avg_loss, acc, f1, bal_acc, horizon_stats, all_preds, all_targets, per_horizon_loss_avg, per_horizon_acc

def train_model(csv_path, root_dir,
                num_epochs=40,
                batch_size=8,
                backbone_lr=1e-5,
                head_lr=2e-4,
                weight_decay=1e-5,
                device="cuda",
                seed=42,
                resample_steps_choices=(20,),
                freeze_backbone_epochs=3,
                early_stop_patience=6,
                use_amp=True,
                results_dir="MV_results"):
    
    set_seed(seed)

    os.makedirs(results_dir, exist_ok=True)
    log_path = os.path.join(results_dir, "train.log")

    logger = logging.getLogger("train_logger")
    logger.setLevel(logging.INFO)
    if logger.hasHandlers():
        logger.handlers.clear()
    fh = logging.FileHandler(log_path)
    fh.setLevel(logging.INFO)
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
    fh.setFormatter(formatter)
    ch.setFormatter(formatter)
    logger.addHandler(fh)
    logger.addHandler(ch)

    logger.info(f"[INFO] Results directory: {results_dir}")
    logger.info(f"[INFO] Using device setup: requested '{device}'")

    device = torch.device(device if torch.cuda.is_available() else "cpu")
    logger.info(f"[INFO] Using device: {device}")

    logger.info("[INFO] Loading dataset...")
    dataset = AlzheimerDataset(csv_path, root_dir, horizons=(6, 12, 24), train=True, apply_augment=True)

    train_idx, test_idx = equal_horizon_test_split(dataset, horizons=(6, 12, 24), test_ratio=0.10, seed=seed, min_train_per_h=1)
    
    train_ds = Subset(dataset, train_idx)
    test_ds = Subset(dataset, test_idx)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_fn, num_workers=0, pin_memory=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_fn, num_workers=0, pin_memory=False)

    logger.info(f"[INFO] Train samples: {len(train_ds)} | Test samples: {len(test_ds)}")

    logger.info("[INFO] Building model...")
    model = AlzheimerPredictor().to(device)

    class_weights = compute_class_weights(dataset)
    if class_weights.shape[0] > 3:
        ce_weights = class_weights[1:4].to(device)
    else:
        ce_weights = class_weights.to(device)
    criterion = nn.CrossEntropyLoss(weight=ce_weights)

    backbone_params = []
    other_params = []
    for name, param in model.named_parameters():
        if "visit_encoder.cnn" in name:
            backbone_params.append(param)
        else:
            other_params.append(param)

    if len(backbone_params) > 0:
        param_groups = [
            {"params": backbone_params, "lr": backbone_lr, "weight_decay": weight_decay},
            {"params": other_params, "lr": head_lr, "weight_decay": weight_decay}
        ]
    else:
        param_groups = [{"params": model.parameters(), "lr": head_lr, "weight_decay": weight_decay}]

    optimizer = optim.AdamW(param_groups)

    total_steps = math.ceil(len(train_loader) * num_epochs)
    warmup_steps = max(1, int(0.03 * total_steps))

    def lr_lambda(current_step):
        if current_step < warmup_steps:
            return float(current_step) / float(max(1, warmup_steps))
        progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    scaler = torch.cuda.amp.GradScaler(enabled=(use_amp and device.type == "cuda"))

    best_f1 = -1.0
    best_ckpt = os.path.join(results_dir, "best_alz_model.pth")
    tmp_ckpt = "best_alz_model.pth" 
    epochs_no_improve = 0

    if freeze_backbone_epochs > 0:
        for name, param in model.named_parameters():
            if "visit_encoder.cnn" in name:
                param.requires_grad = False
        logger.info(f"[INFO] Backbone (visit_encoder.cnn) frozen for first {freeze_backbone_epochs} epochs.")

    history = {
        "train_loss": [], "test_loss": [],
        "train_f1": [], "test_f1": [],
        "train_acc": [], "test_acc": [], "test_bal_acc": [],
        "test_loss_h6": [], "test_loss_h12": [], "test_loss_h24": [],
        "test_acc_h6": [], "test_acc_h12": [], "test_acc_h24": [],
        "train_loss_h6": [], "train_loss_h12": [], "train_loss_h24": [],
        "train_acc_h6": [], "train_acc_h12": [], "train_acc_h24": []
    }

    for epoch in range(1, num_epochs + 1):
        logger.info(f"\n===== Epoch {epoch}/{num_epochs} =====")

        if epoch == freeze_backbone_epochs + 1:
            for name, param in model.named_parameters():
                if "visit_encoder.cnn" in name:
                    param.requires_grad = True
            logger.info("[INFO] Unfroze backbone parameters; training full model now.")

        (train_loss, train_acc, train_f1, train_bal_acc,
         train_per_h_loss, train_per_h_acc) = train_one_epoch(model, train_loader, optimizer, criterion, device, scaler, clip_grad_norm=1.0)

        scheduler.step()

        (test_loss, test_acc, test_f1, test_bal_acc,
         horizon_stats, test_preds, test_targets,
         test_per_h_loss, test_per_h_acc) = validate_one_epoch(model, test_loader, criterion, device)

        # append to history
        history["train_loss"].append(train_loss)
        history["test_loss"].append(test_loss)
        history["train_f1"].append(train_f1)
        history["test_f1"].append(test_f1)
        history["train_acc"].append(train_acc)
        history["test_acc"].append(test_acc)
        history["test_bal_acc"].append(test_bal_acc)

        history["train_loss_h6"].append(train_per_h_loss[6])
        history["train_loss_h12"].append(train_per_h_loss[12])
        history["train_loss_h24"].append(train_per_h_loss[24])

        history["train_acc_h6"].append(train_per_h_acc[6])
        history["train_acc_h12"].append(train_per_h_acc[12])
        history["train_acc_h24"].append(train_per_h_acc[24])

        history["test_loss_h6"].append(test_per_h_loss[6])
        history["test_loss_h12"].append(test_per_h_loss[12])
        history["test_loss_h24"].append(test_per_h_loss[24])

        history["test_acc_h6"].append(test_per_h_acc[6])
        history["test_acc_h12"].append(test_per_h_acc[12])
        history["test_acc_h24"].append(test_per_h_acc[24])

        logger.info(f"[INFO] Train Loss: {train_loss:.4f} | Acc: {train_acc:.4f} | F1(macro): {train_f1:.4f}")
        logger.info(f"[INFO] Test  Loss: {test_loss:.4f} | Acc: {test_acc:.4f} | F1(macro): {test_f1:.4f} | BalAcc: {test_bal_acc:.4f}")

        for h in [6, 12, 24]:
            if horizon_stats[h]["total"] > 0:
                acc_h = horizon_stats[h]["correct"] / horizon_stats[h]["total"]
                logger.info(f"    Horizon {h}m Acc: {acc_h:.4f} ({horizon_stats[h]['correct']}/{horizon_stats[h]['total']})")

        if test_f1 > best_f1:
            best_f1 = test_f1
            epochs_no_improve = 0
            torch.save({
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(),
                "scaler_state": scaler.state_dict() if scaler is not None else None,
                "val_f1": test_f1
            }, tmp_ckpt)
            shutil.copyfile(tmp_ckpt, best_ckpt)
            logger.info(f"[INFO] New best model saved (Test F1={test_f1:.4f}) -> {best_ckpt}")
        else:
            epochs_no_improve += 1
            logger.info(f"[INFO] No improvement for {epochs_no_improve} epoch(s) (best Test F1={best_f1:.4f})")

        if epochs_no_improve >= early_stop_patience:
            logger.info(f"[INFO] Early stopping triggered (no improvement in {early_stop_patience} epochs).")
            break

    hist_path = os.path.join(results_dir, "history.npy")
    try:
        np.save(hist_path, history)
        logger.info(f"[INFO] Saved training history -> {hist_path}")
    except Exception as e:
        logger.warning(f"[WARN] Could not save history: {e}")

    logger.info("[INFO] Loading best checkpoint for final evaluation...")
    chk = torch.load(best_ckpt, map_location=device)
    model.load_state_dict(chk["model_state"])
    model.eval()

    all_preds, all_targets = [], []
    all_horizons = [] 
    
    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Final Test Eval"):
            imgs = batch["imgs"].to(device)
            months = batch["months"].to(device)
            mask = batch["mask"].to(device)
            horizon = batch["horizon"].to(device)
            targets = batch["target_diag"].to(device) - 1

            outputs = model(imgs, months, mask, horizon)
            _, preds = outputs.max(1)
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())
            all_horizons.extend(horizon.cpu().numpy()) # Store horizons

    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)
    all_horizons = np.array(all_horizons)

    logger.info("[INFO] Final metrics on Test set:")
    logger.info(f"Accuracy: {accuracy_score(all_targets, all_preds):.4f}")
    logger.info(f"Balanced Accuracy: {balanced_accuracy_score(all_targets, all_preds):.4f}")
    logger.info(f"Macro F1: {f1_score(all_targets, all_preds, average='macro'):.4f}")
    logger.info("Overall Classification report:")
    logger.info("\n" + classification_report(all_targets, all_preds, target_names=["CN", "MCI", "AD"]))

    logger.info("\n" + "="*50)
    logger.info(" DETAILED CLASSIFICATION REPORT PER HORIZON")
    logger.info("="*50)
    
    for h in [6, 12, 24]:
        mask_h = (all_horizons == h)
        if np.sum(mask_h) > 0:
            y_true_h = all_targets[mask_h]
            y_pred_h = all_preds[mask_h]
            logger.info(f"\n--- Horizon: {h} Months (n={len(y_true_h)}) ---")
            logger.info("\n" + classification_report(y_true_h, y_pred_h, target_names=["CN", "MCI", "AD"], zero_division=0))
        else:
            logger.info(f"\n--- Horizon: {h} Months (No samples found) ---")
    logger.info("="*50 + "\n")

    # Plots
    cm = confusion_matrix(all_targets, all_preds)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["CN", "MCI", "AD"], yticklabels=["CN", "MCI", "AD"])
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix (Test)")
    cm_path = os.path.join(results_dir, "confusion_matrix.png")
    plt.tight_layout()
    plt.savefig(cm_path, dpi=150)
    plt.show()
    logger.info(f"[INFO] Saved confusion matrix -> {cm_path}")

    # Loss Plot
    epochs_ran = len(history["test_loss"])
    x = np.arange(1, epochs_ran + 1)
    plt.figure(figsize=(10, 6))
    plt.plot(x, history["train_loss_h6"], '--', label="Train Loss 6m", marker='o')
    plt.plot(x, history["test_loss_h6"], '-', label="Test Loss 6m", marker='o')
    plt.plot(x, history["train_loss_h12"], '--', label="Train Loss 12m", marker='o')
    plt.plot(x, history["test_loss_h12"], '-', label="Test Loss 12m", marker='o')
    plt.plot(x, history["train_loss_h24"], '--', label="Train Loss 24m", marker='o')
    plt.plot(x, history["test_loss_h24"], '-', label="Test Loss 24m", marker='o')
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Loss by Horizon")
    plt.legend(fontsize=9)
    plt.grid(True, alpha=0.3)
    loss_plot_path = os.path.join(results_dir, "loss_by_horizon.png")
    plt.tight_layout()
    plt.savefig(loss_plot_path, dpi=150)
    plt.show()
    logger.info(f"[INFO] Saved loss plot -> {loss_plot_path}")

    plt.figure(figsize=(10, 6))
    plt.plot(x, history["train_acc_h6"], '--', label="Train Acc 6m", marker='o')
    plt.plot(x, history["test_acc_h6"], '-', label="Test Acc 6m", marker='o')
    plt.plot(x, history["train_acc_h12"], '--', label="Train Acc 12m", marker='o')
    plt.plot(x, history["test_acc_h12"], '-', label="Test Acc 12m", marker='o')
    plt.plot(x, history["train_acc_h24"], '--', label="Train Acc 24m", marker='o')
    plt.plot(x, history["test_acc_h24"], '-', label="Test Acc 24m", marker='o')
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Accuracy by Horizon")
    plt.legend(fontsize=9)
    plt.grid(True, alpha=0.3)
    acc_plot_path = os.path.join(results_dir, "acc_by_horizon.png")
    plt.tight_layout()
    plt.savefig(acc_plot_path, dpi=150)
    plt.show()
    logger.info(f"[INFO] Saved accuracy plot -> {acc_plot_path}")

    logger.info("[INFO] Done. Returning history and best checkpoint path.")
    return history, best_ckpt

if __name__ == "__main__":
    CSV = r"C:\Users\Akshant Verma\Alzheimer's thesis\FINAL_DATASET_MV\master_metadata.csv"
    ROOT = r"C:\Users\Akshant Verma\Alzheimer's thesis\FINAL_DATASET_MV"

    history, best_ckpt = train_model(
        CSV,
        ROOT,
        num_epochs=40,
        batch_size=2,
        backbone_lr=1e-5,
        head_lr=2e-4,
        weight_decay=1e-5,
        device="cuda" if torch.cuda.is_available() else "cpu",
        seed=42,
        freeze_backbone_epochs=3,
        early_stop_patience=8,
        use_amp=True,
        results_dir="MV_results"
    )