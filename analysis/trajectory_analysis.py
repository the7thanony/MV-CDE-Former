import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from torch.utils.data import Subset

from src.models.alzheimer_model import AlzheimerPredictor
from src.data.PyTorch_dataset_collate import AlzheimerDataset, collate_fn
from torch.utils.data import DataLoader


def run_combined_trajectory(model, dataset, device, samples_per_class=10):
    print(f"\n--- Running Combined Trajectory Analysis (N={samples_per_class} per group) ---")
    model.eval()
    groups = {"CN": [], "Stable MCI": [], "Converter": []}

    for i in range(len(dataset)):
        sample = dataset[i]
        target = sample["target_diag"].item()
        hist_labels = sample["seq_labels"]
        if len(hist_labels) == 0: continue
        last_hist = hist_labels[-1].item()
        category = None
        if target == 1 and last_hist == 1: category = "CN"
        elif target == 2 and last_hist == 2: category = "Stable MCI"
        elif target == 3 and last_hist == 2: category = "Converter"
        if category and len(groups[category]) < samples_per_class:
            groups[category].append(i)
        if all(len(v) >= samples_per_class for v in groups.values()):
            break

    print(f"   -> Found: { {k: len(v) for k, v in groups.items()} }")

    plt.figure(figsize=(10, 7))
    horizons_to_test = [6, 12, 24]

    styles = {
        "CN": {"color": "#1f77b4", "label": "Healthy Control"},
        "Stable MCI": {"color": "#2ca02c", "label": "Stable MCI"},
        "Converter": {"color": "#d62728", "label": "MCI-to-AD Converter"}
    }

    for label, indices in groups.items():
        if not indices: continue
        color = styles[label]["color"]
        display_label = styles[label]["label"]
        group_curves = []

        for i, idx in enumerate(indices):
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
            group_curves.append(probs_over_time)

            lbl = display_label if i == 0 else None
            plt.plot(horizons_to_test, probs_over_time, color=color, alpha=0.15, linewidth=1)

        if group_curves:
            mean_curve = np.mean(np.array(group_curves), axis=0)
            plt.plot(horizons_to_test, mean_curve, color=color, alpha=1.0, linewidth=4,
                     marker='o', markersize=8, label=display_label + " (Mean)")

    plt.title("Longitudinal Phenotyping", fontsize=16, fontweight='bold')
    plt.xlabel("Future Prediction Horizon (Months)", fontsize=12)
    plt.ylabel("Predicted Probability of Alzheimer's", fontsize=12)
    plt.ylim(-0.05, 1.05)
    plt.xticks([6, 12, 24])
    plt.axhspan(0.0, 0.2, facecolor='green', alpha=0.05) 
    plt.axhspan(0.8, 1.0, facecolor='red', alpha=0.05)   
    plt.legend(fontsize=11, loc='center right')
    plt.grid(True, linestyle='--', alpha=0.3)
    plt.tight_layout()

    save_path = "combined_trajectories.png"

    plt.savefig(save_path, dpi=300)
    plt.show()
    print(f"Saved {save_path}")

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

    run_combined_trajectory(model, val_dataset, device, samples_per_class=10)