import torch
import torch.nn as nn
import torch.optim as optim
import os
import math
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_score, recall_score

from src.data.PyTorch_dataset_collate import AlzheimerDataset, collate_fn
from train import train_one_epoch, validate_one_epoch, compute_class_weights, set_seed
from src.models.ablation_models import FlexibleAblationModel

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def run_rigorous_training(variant_name, csv_path, root_dir, device, 
                          results_dir_base):  
    
    print(f"\n" + "="*60)
    print(f"   STARTING RIGOROUS ABLATION: {variant_name.upper()}")
    print(f"="*60)

    NUM_EPOCHS = 40
    BATCH_SIZE = 2 
    BACKBONE_LR = 1e-5
    HEAD_LR = 2e-4
    WEIGHT_DECAY = 1e-5
    PATIENCE = 8
    FREEZE_EPOCHS = 3
    SEED = 42
    
    set_seed(SEED)

    save_dir = os.path.join(results_dir_base, variant_name)
    os.makedirs(save_dir, exist_ok=True)
    
    log_csv_path = os.path.join(save_dir, f"training_log_{variant_name}.csv")

    dataset = AlzheimerDataset(csv_path, root_dir, horizons=(6, 12, 24), train=True, apply_augment=True)
    labels = np.array([s["target_diag"] for s in dataset.samples])
    indices = np.arange(len(dataset))
    
    train_idx, val_idx = train_test_split(indices, test_size=0.1, stratify=labels, random_state=SEED)
    train_loader = DataLoader(Subset(dataset, train_idx), batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(Subset(dataset, val_idx), batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)

    model = FlexibleAblationModel(variant_type=variant_name).to(device)
    param_count = count_parameters(model)
    print(f"[INFO] Model Variant: {variant_name} | Parameter Count: {param_count:,}")

    class_weights = compute_class_weights(dataset)
    if class_weights.shape[0] > 3:
        ce_weights = class_weights[1:4].to(device)
    else:
        ce_weights = class_weights.to(device)
    criterion = nn.CrossEntropyLoss(weight=ce_weights)

    backbone_params = []
    other_params = []
    for name, param in model.named_parameters():
        if "history_encoder" in name and "cnn" in name: 
            backbone_params.append(param)
        else:
            other_params.append(param)
            
    optimizer = optim.AdamW([
        {"params": backbone_params, "lr": BACKBONE_LR, "weight_decay": WEIGHT_DECAY},
        {"params": other_params, "lr": HEAD_LR, "weight_decay": WEIGHT_DECAY}
    ])

    total_steps = math.ceil(len(train_loader) * NUM_EPOCHS)
    warmup_steps = max(1, int(0.03 * total_steps))
    
    def lr_lambda(current_step):
        if current_step < warmup_steps:
            return float(current_step) / float(max(1, warmup_steps))
        progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.cuda.amp.GradScaler()

    best_f1 = -1.0
    epochs_no_improve = 0
    epoch_logs = []

    if FREEZE_EPOCHS > 0:
        for name, param in model.named_parameters():
            if "cnn" in name: param.requires_grad = False
        print(f"[INFO] Backbone frozen for first {FREEZE_EPOCHS} epochs.")

    for epoch in range(1, NUM_EPOCHS + 1):
        start_time = time.time()

        if epoch == FREEZE_EPOCHS + 1:
            for name, param in model.named_parameters():
                if "cnn" in name: param.requires_grad = True
            print("[INFO] Unfreezing backbone.")

        train_loss, train_acc, train_f1, _, _, _ = train_one_epoch(
            model, train_loader, optimizer, criterion, device, scaler
        )
        scheduler.step()

        (val_loss, val_acc, val_f1, val_bal, 
         horizon_stats, val_preds, val_targets, 
         _, val_per_h_acc) = validate_one_epoch(
            model, val_loader, criterion, device
        )

        val_precision = precision_score(val_targets, val_preds, average='macro', zero_division=0)
        val_recall = recall_score(val_targets, val_preds, average='macro', zero_division=0)
        
        epoch_duration = time.time() - start_time
        
        print(f"Epoch {epoch}: Val F1 {val_f1:.4f} | Prec {val_precision:.4f} | Rec {val_recall:.4f} | Time: {epoch_duration:.1f}s")

        log_entry = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "train_f1": train_f1,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "val_f1": val_f1,
            "val_precision": val_precision,
            "val_recall": val_recall,
            "val_bal_acc": val_bal,
            "val_acc_6m": val_per_h_acc[6],
            "val_acc_12m": val_per_h_acc[12],
            "val_acc_24m": val_per_h_acc[24],
            "epoch_seconds": epoch_duration,
            "param_count": param_count
        }
        epoch_logs.append(log_entry)

        pd.DataFrame(epoch_logs).to_csv(log_csv_path, index=False)

        if val_f1 > best_f1:
            best_f1 = val_f1
            epochs_no_improve = 0
            torch.save(model.state_dict(), os.path.join(save_dir, "best_model.pth"))
            np.save(os.path.join(save_dir, "best_preds.npy"), np.array(val_preds))
            np.save(os.path.join(save_dir, "best_targets.npy"), np.array(val_targets))
        else:
            epochs_no_improve += 1
            
        if epochs_no_improve >= PATIENCE:
            print(f"[INFO] Early stopping at epoch {epoch}")
            break
            
    print(f"--> FINISHED {variant_name}. Best F1: {best_f1:.4f}")
    return best_f1

if __name__ == "__main__":
    CSV = r"C:\Users\Akshant Verma\Alzheimer's thesis\final_dataset_multiview\master_metadata.csv"
    ROOT = r"C:\Users\Akshant Verma\Alzheimer's thesis\final_dataset_multiview"
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    RESULTS_BASE = r"D:\results_nohead"  

    os.makedirs(RESULTS_BASE, exist_ok=True)
    
    results = {}

    
    # 2. LSTM vs CDE
    results["LSTM (No CDE)"] = run_rigorous_training("lstm", CSV, ROOT, DEVICE, RESULTS_BASE)
    
    # 3. No Transformer Head vs Full
    results["No Transf. Head"] = run_rigorous_training("no_head", CSV, ROOT, DEVICE, RESULTS_BASE)
    
    # 4. Full Method
    results["Full Method"] = run_rigorous_training("full", CSV, ROOT, DEVICE, RESULTS_BASE)

    print("\n\n" + "="*30)
    print("FINAL ABLATION TABLE")
    print("="*30)
    for k, v in results.items():
        print(f"{k}: {v:.4f}")
        
    summary_df = pd.DataFrame(list(results.items()), columns=["Variant", "Best_Macro_F1"])
    summary_df.to_csv(os.path.join(RESULTS_BASE, "final_summary.csv"), index=False)
    print(f"\n[INFO] All results saved to {RESULTS_BASE}")