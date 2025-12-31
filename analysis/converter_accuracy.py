import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import pandas as pd
from sklearn.model_selection import train_test_split 
from torch.utils.data import Subset

from src.models.alzheimer_model import AlzheimerPredictor
from src.data.PyTorch_dataset_collate import AlzheimerDataset, collate_fn
from torch.utils.data import DataLoader

def analyze_advanced_metrics(model, loader, device):
    print("--- Running Advanced Clinical Analysis (Validation Set Only) ---")
    model.eval()
    
    results = []
    
    with torch.no_grad():
        for batch in tqdm(loader, desc="Inference"):
            imgs = batch["imgs"].to(device)
            months = batch["months"].to(device)
            mask = batch["mask"].to(device)
            horizon = batch["horizon"].to(device)
            targets = batch["target_diag"].to(device) - 1 
            
            logits = model(imgs, months, mask, horizon)
            probs = F.softmax(logits, dim=1) 
            conf, preds = torch.max(probs, 1)
            
            for i in range(len(targets)):
                seq_len = int(mask[i].sum())
                if seq_len > 0:
                    last_hist_label = batch["seq_labels"][i][seq_len-1].item() 
                else:
                    last_hist_label = 0

                res = {
                    "subject": batch["subjects"][i],
                    "horizon": horizon[i].item(),
                    "history_last_diag": last_hist_label, 
                    "target_diag": targets[i].item() + 1, 
                    "pred_diag": preds[i].item() + 1,
                    "confidence": conf[i].item(),
                    "prob_AD": probs[i][2].item(), 
                    "correct": (preds[i].item() == targets[i].item())
                }
                results.append(res)
                
    df = pd.DataFrame(results)
    return df

def analyze_converters(df):
    converters = df[(df["history_last_diag"] == 2) & (df["target_diag"] == 3)]
    stable_mci = df[(df["history_last_diag"] == 2) & (df["target_diag"] == 2)]
    
    print("\n====== CLINICAL SUBGROUP ANALYSIS (VALIDATION ONLY) ======")
    
    if len(converters) > 0:
        acc_conv = converters["correct"].mean()
        print(f"1. MCI-to-AD Converters (N={len(converters)})")
        print(f"   -> Accuracy: {acc_conv*100:.2f}%")
    else:
        print("No MCI-to-AD converters in the validation set (Sample too small).")

    if len(stable_mci) > 0:
        acc_stable = stable_mci["correct"].mean()
        print(f"2. Stable MCI (N={len(stable_mci)})")
        print(f"   -> Accuracy: {acc_stable*100:.2f}%")

def plot_risk_stratification(df):
    plt.figure(figsize=(8, 6))
    
    colors_list = ['#1f77b4', '#2ca02c', '#d62728'] 
    custom_palette = {1: colors_list[0], 2: colors_list[1], 3: colors_list[2]}
    
    ax = sns.boxplot(
        data=df, 
        x="target_diag", 
        y="prob_AD", 
        hue="target_diag", 
        palette=custom_palette, 
        legend=False,
        flierprops={"marker": "o", "markersize": 6, "markeredgewidth": 0.5} 
    )
    
    for artist in ax.lines:
        if artist.get_linestyle() == "None":
            x_pos = artist.get_xdata()[0]
            idx = int(round(x_pos))
            
            if 0 <= idx < 3:
                col = colors_list[idx]
                artist.set_markerfacecolor(col)
                artist.set_markeredgecolor(col) 
                artist.set_alpha(0.6) 
    
    plt.xticks([0, 1, 2], ['True CN', 'True MCI', 'True AD'])
    plt.ylabel("Predicted Probability of Alzheimer's")
    plt.title("Risk Stratification (Validation Set Only)")
    plt.tight_layout()
    plt.savefig("risk_stratification_val_colored.png", dpi=300)
    plt.show()
    print("Saved risk_stratification_val_colored.png")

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
    
    print(f"[INFO] Full Dataset: {len(full_dataset)} -> Validation Subset: {len(val_dataset)}")
    
    loader = DataLoader(val_dataset, batch_size=8, shuffle=False, collate_fn=collate_fn)
    
    model = AlzheimerPredictor().to(device)
    chk = torch.load(CKPT, map_location=device)
    model.load_state_dict(chk["model_state"])
    
    df_results = analyze_advanced_metrics(model, loader, device)
    
    analyze_converters(df_results)
    plot_risk_stratification(df_results)