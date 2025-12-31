import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
from tqdm import tqdm
import cv2

from src.models.alzheimer_model import AlzheimerPredictor
from src.data.PyTorch_dataset_collate import AlzheimerDataset, collate_fn
from torch.utils.data import DataLoader

def generate_population_tsne(model, loader, device):
    print("--- Generating Population t-SNE ---")
    model.eval()
    all_feats = []
    all_labels = []

    with torch.no_grad():
        for batch in tqdm(loader, desc="Extracting Features"):
            imgs = batch["imgs"].to(device)
            months = batch["months"].to(device)
            mask = batch["mask"].to(device)
            horizon = batch["horizon"].to(device)
            targets = batch["target_diag"].to(device) - 1

            visit_tokens = model.history_encoder(imgs, mask)
            
            traj_readout, mask_resampled = model.neural_cde(visit_tokens, months, mask, return_traj=True)
            traj_refined = model.traj_encoder(traj_readout, mask=mask_resampled)

            all_feats.append(traj_refined.cpu().numpy())
            all_labels.append(targets.cpu().numpy())

    X = np.concatenate(all_feats, axis=0)
    y = np.concatenate(all_labels, axis=0)

    print(f"Running t-SNE on {X.shape[0]} samples...")
    tsne = TSNE(n_components=2, perplexity=30, random_state=42, init='pca', learning_rate='auto')
    X_embedded = tsne.fit_transform(X)

    plt.figure(figsize=(10, 8))
    class_names = ['CN', 'MCI', 'AD']
    colors = ['#1f77b4', '#2ca02c', '#d62728'] 

    for i, c_name in enumerate(class_names):
        indices = (y == i)
        plt.scatter(X_embedded[indices, 0], X_embedded[indices, 1], 
                    c=colors[i], label=c_name, alpha=0.7, s=40, edgecolors='w', linewidth=0.5)

    plt.legend(fontsize=12)
    plt.title("t-SNE of Patient Latent Space (Validation Set)", fontsize=14)
    plt.xlabel("Dimension 1")
    plt.ylabel("Dimension 2")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("population_tsne.png", dpi=300)
    plt.show()
    print("Saved 'population_tsne.png'")

if __name__ == "__main__":
    CSV = r"C:\Users\Akshant Verma\Alzheimer's thesis\FINAL_DATASET_MV\master_metadata.csv"
    ROOT = r"C:\Users\Akshant Verma\Alzheimer's thesis\FINAL_DATASET_MV"
    CKPT = r"MV_results\best_alz_model.pth"
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    val_dataset = AlzheimerDataset(CSV, ROOT, train=False, apply_augment=False) 
    val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False, collate_fn=collate_fn)

    model = AlzheimerPredictor().to(device)
    checkpoint = torch.load(CKPT, map_location=device)
    model.load_state_dict(checkpoint["model_state"])

    generate_population_tsne(model, val_loader, device)
    
