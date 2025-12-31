import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import pandas as pd
from sklearn.model_selection import train_test_split 
from torch.utils.data import Subset
import random

from src.models.alzheimer_model import AlzheimerPredictor
from src.data.PyTorch_dataset_collate import AlzheimerDataset, collate_fn
from torch.utils.data import DataLoader

def run_sparsity_test(model, dataset, device, drop_rates=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6]):
    print("\n--- Running Missing Data Stress Test ---")
    model.eval()
    
    accuracies = []
    loader = DataLoader(dataset, batch_size=8, shuffle=False, collate_fn=collate_fn)
    
    for rate in drop_rates:
        print(f"   -> Testing with {int(rate*100)}% simulated missing visits...")
        correct = 0
        total = 0
        
        with torch.no_grad():
            for batch in loader:
                imgs = batch["imgs"].to(device)
                months = batch["months"].to(device)
                mask = batch["mask"].to(device)
                horizon = batch["horizon"].to(device)
                targets = batch["target_diag"].to(device) - 1
                
                if rate > 0:
                    B, T = mask.shape
                    drop_mask = torch.rand(B, T, device=device) > rate
                    drop_mask[:, 0] = True
                    mask = mask & drop_mask

                logits = model(imgs, months, mask, horizon)
                _, preds = torch.max(logits, 1)
                
                correct += (preds == targets).sum().item()
                total += targets.size(0)
        
        acc = correct / total
        accuracies.append(acc)
        print(f"      Accuracy: {acc:.4f}")

    plt.figure(figsize=(8, 6))
    plt.plot(np.array(drop_rates)*100, np.array(accuracies)*100, marker='o', linewidth=3, markersize=10, color='#d62728')
    plt.xlabel("Percentage of Visits Dropped (%)")
    plt.ylabel("Classification Accuracy (%)")
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.ylim(70, 100) # Zoom in to show stability

    for r, a in zip(drop_rates, accuracies):
        plt.text(r*100, a*100 + 0.5, f"{a*100:.1f}%", ha='center', fontsize=12, fontweight='bold')

    plt.tight_layout()
    plt.savefig("sparsity_robustness.png", dpi=300)
    plt.show()
    print("Saved sparsity_robustness.png")


def run_trajectory_analysis(model, dataset, device):
    print("\n--- Running Patient Trajectory Analysis ---")
    model.eval()
    
    targets_found = {"CN": None, "Stable MCI": None, "Converter": None}
    
    for i in range(len(dataset)):
        sample = dataset[i]
        target = sample["target_diag"].item() 
        
        hist_labels = sample["seq_labels"]
        last_hist = hist_labels[-1].item()
        
        if targets_found["CN"] is None and target == 1 and last_hist == 1:
            targets_found["CN"] = i
        elif targets_found["Stable MCI"] is None and target == 2 and last_hist == 2:
            targets_found["Stable MCI"] = i
        elif targets_found["Converter"] is None and target == 3 and last_hist == 2:
            targets_found["Converter"] = i
            
        if all(v is not None for v in targets_found.values()):
            break
            
    print(f"   -> Found Indices: {targets_found}")
    
    horizons_to_test = [6, 12, 24]
    
    plt.figure(figsize=(10, 6))
    colors = {"CN": "#1f77b4", "Stable MCI": "#2ca02c", "Converter": "#d62728"}
    markers = {"CN": "o", "Stable MCI": "s", "Converter": "^"}
    
    for label, idx in targets_found.items():
        if idx is None: continue
        
        sample = dataset[idx]
        imgs = sample["imgs"].unsqueeze(0).to(device)
        months = sample["months"].unsqueeze(0).to(device)
        T = imgs.shape[1]
        mask = torch.ones((1, T), dtype=torch.bool).to(device)
        
        probs_over_time = []
        
        for h in horizons_to_test:
            h_tensor = torch.tensor([h], dtype=torch.float32).to(device)
            
            with torch.no_grad():
                logits = model(imgs, months, mask, h_tensor)
                probs = F.softmax(logits, dim=1)
                p_ad = probs[0, 2].item()
                probs_over_time.append(p_ad)
        
        plt.plot(horizons_to_test, probs_over_time, label=f"Patient Type: {label}", 
                 color=colors[label], marker=markers[label], linewidth=2, markersize=8)

    plt.title("Longitudinal Risk Consistency (Case Studies)")
    plt.xlabel("Future Prediction Horizon (Months)")
    plt.ylabel("Predicted Probability of Alzheimer's")
    plt.ylim(-0.05, 1.05)
    plt.xticks([6, 12, 24])
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.3)
    plt.tight_layout()
    plt.savefig("patient_trajectories.png", dpi=300)
    plt.show()
    print("Saved patient_trajectories.png")


if __name__ == "__main__":

    CSV = r"C:\Users\Akshant Verma\Alzheimer's thesis\FINAL_DATASET_MV\master_metadata.csv"
    ROOT = r"C:\Users\Akshant Verma\Alzheimer's thesis\FINAL_DATASET_MV"
    CKPT = r"MV_results\best_alz_model.pth"
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    full_dataset = AlzheimerDataset(CSV, ROOT, train=True, apply_augment=False)
    
    labels = np.array([s["target_diag"] for s in full_dataset.samples])
    indices = np.arange(len(full_dataset))
    _, val_idx = train_test_split(indices, test_size=0.1, stratify=labels, random_state=42)
    val_dataset = Subset(full_dataset, val_idx)
    
    print(f"[INFO] Validation Subset: {len(val_dataset)}")
    
    model = AlzheimerPredictor().to(device)
    chk = torch.load(CKPT, map_location=device)
    model.load_state_dict(chk["model_state"])
    
    run_sparsity_test(model, val_dataset, device)
    run_trajectory_analysis(model, val_dataset, device)