import os
import random
import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

from src.data.PyTorch_dataset_collate import AlzheimerDataset, collate_fn
from src.models.alzheimer_model import AlzheimerPredictor

CSV = r"C:\Users\Akshant Verma\Alzheimer's thesis\final_dataset_multiview\master_metadata.csv"
ROOT = r"C:\Users\Akshant Verma\Alzheimer's thesis\final_dataset_multiview"
CKPT = os.path.join("MV_results", "best_alz_model.pth")
RESULTS_DIR = "results/trajectories"
N_PATIENTS = 10  # how many patients to visualize
RANDOM_SEED = 44
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PCA_COMPONENTS = 3  

os.makedirs(RESULTS_DIR, exist_ok=True)
torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
random.seed(RANDOM_SEED)


def to_tensor(x, dtype=None):

    if torch.is_tensor(x):
        t = x
    else:
        try:
            t = torch.tensor(x)
        except Exception:
            t = torch.from_numpy(np.array(x))
    if dtype is not None:
        t = t.type(dtype)
    return t


def prepare_sample(sample):

    if "months" in sample:
        months = to_tensor(sample["months"], dtype=torch.float32)
        if months.dim() == 0:
            months = months.unsqueeze(0)
    else:
        raise KeyError("Sample missing 'months' field.")

    T = months.shape[0] if months.dim() == 1 else months.shape[1]

    if "mask" in sample:
        mask = to_tensor(sample["mask"]).bool()
    else:
        for alt in ("visit_mask", "vis_mask", "masks", "valid", "visit_valid", "seq_labels"):
            if alt in sample:
                mask = to_tensor(sample[alt]).bool()
                break
        else:
            mask = torch.ones(T, dtype=torch.bool)

    if "imgs" not in sample:
        raise KeyError("Sample missing 'imgs' field.")
    imgs = sample["imgs"]
    if isinstance(imgs, (list, tuple)):

        imgs_t = []
        for im in imgs:
            t = to_tensor(im)
            imgs_t.append(t)
        imgs = torch.stack(imgs_t)  
    else:
        imgs = to_tensor(imgs)

    if imgs.dim() == 4:
        imgs = imgs.unsqueeze(0)  
    elif imgs.dim() == 5:
        if imgs.size(0) != 1 and imgs.size(0) == T:
            imgs = imgs.unsqueeze(0) 
        elif imgs.size(0) == 1:
            pass
        else:
            imgs = imgs.view(1, T, imgs.size(-3), imgs.size(-2), imgs.size(-1))

    if "horizon" in sample:
        horizon = to_tensor(sample["horizon"]).long()
        if horizon.dim() == 0:
            horizon = horizon.unsqueeze(0)
    else:
        horizon = torch.tensor([6], dtype=torch.long)

    if months.dim() == 1:
        months = months.unsqueeze(0)
    if mask.dim() == 1:
        mask = mask.unsqueeze(0)
    if months.shape[1] != mask.shape[1]:
        minT = min(months.shape[1], mask.shape[1])
        months = months[:, :minT]
        mask = mask[:, :minT]
        imgs = imgs[:, :minT, ...]

    imgs = imgs.to(DEVICE)
    months = months.to(DEVICE)
    mask = mask.to(DEVICE)
    horizon = horizon.to(DEVICE)

    return imgs, months, mask, horizon

print("Loading model...")
model = AlzheimerPredictor()
if not os.path.exists(CKPT):
    raise FileNotFoundError(f"Checkpoint not found: {CKPT}")
chk = torch.load(CKPT, map_location="cpu")
model.load_state_dict(chk["model_state"])
model.to(DEVICE)
model.eval()
print("Loaded checkpoint:", CKPT)

dataset = AlzheimerDataset(CSV, ROOT, horizons=(6, 12, 24), train=True, apply_augment=False)
print(f"[INFO] Built dataset with {len(dataset)} samples.")

example_sample = dataset[0]
print(f"[DEBUG] Example sample keys: {list(example_sample.keys())}")

indices = list(range(len(dataset)))
chosen = random.sample(indices, min(N_PATIENTS, len(indices)))
print("Selected sample indices:", chosen)

for idx in chosen:
    sample = dataset[idx]
    print(f"\n[INFO] Visualizing sample index {idx}. Sample keys: {list(sample.keys())}")
    try:
        imgs, months, mask, horizon = prepare_sample(sample)
    except Exception as e:
        print(f"[ERROR] Could not prepare sample {idx}: {e}")
        continue

    with torch.no_grad():
        visit_tokens = model.history_encoder(imgs, mask)  
        B, T, D = visit_tokens.shape

        S = max(4, int(getattr(model.neural_cde, "resample_steps", 20)))
        try:
            res = model.neural_cde._resample_batch(visit_tokens, months, mask, S, device=DEVICE)
        except TypeError:
            res = model.neural_cde._resample_batch(visit_tokens, months, mask, S)

        if isinstance(res, (tuple, list)):
            if len(res) == 2:
                X_resampled, t_grid = res
                resampled_mask = None
            elif len(res) == 3:
                X_resampled, t_grid, resampled_mask = res
            else:
                X_resampled, t_grid = res[0], res[1]
                resampled_mask = res[2] if len(res) > 2 else None
        else:
            raise RuntimeError("Unexpected return from _resample_batch; expected tuple/list of length 2 or 3.")
        
        traj_readout = model.neural_cde(visit_tokens, months, mask, return_traj=True)  

        if isinstance(traj_readout, (tuple, list)):
            traj_tensor = traj_readout[0]
        else:
            traj_tensor = traj_readout

        if torch.is_tensor(traj_tensor):
            traj = traj_tensor.detach().cpu().numpy()[0]
        else:
            traj = np.asarray(traj_tensor)
            if isinstance(traj, torch.Tensor):
                traj = traj.detach().cpu().numpy()
            traj = traj[0]
            
        if torch.is_tensor(t_grid):
            t_grid_np = t_grid.detach().cpu().numpy()
        else:
            t_grid_np = np.array(t_grid)

        mask_b = mask[0].cpu().bool()
        valid_idx = torch.nonzero(mask_b, as_tuple=False).squeeze(1).cpu().numpy()
        if valid_idx.size == 0:
            print(f"[WARN] No valid visits for sample {idx}; skipping.")
            continue
        t_b = months[0, valid_idx].cpu().numpy()
        if t_b.size == 1:
            t_b_norm = np.array([0.0])
        else:
            max_t = float(t_b.max())
            if max_t == 0:
                t_b_norm = np.zeros_like(t_b)
            else:
                t_b_norm = t_b / (max_t + 1e-8)
        visit_positions = [int(np.argmin(np.abs(t_grid_np - tb))) for tb in t_b_norm]

    if traj.shape[1] <= PCA_COMPONENTS:
        traj_2d = traj[:, :PCA_COMPONENTS]
    else:
        pca = PCA(n_components=PCA_COMPONENTS)
        traj_2d = pca.fit_transform(traj)

    plt.figure(figsize=(6, 6))
    plt.plot(traj_2d[:, 0], traj_2d[:, 1], '-o', linewidth=2, markersize=4, label='NeuralCDE trajectory')
    sc = plt.scatter(traj_2d[:, 0], traj_2d[:, 1], c=np.linspace(0, 1, traj_2d.shape[0]), cmap='viridis', s=30)
    plt.colorbar(sc, label='resampled t (normalized)')

    for i, pos in enumerate(visit_positions):
        if pos < 0 or pos >= traj_2d.shape[0]:
            continue
        x, y = traj_2d[pos, 0], traj_2d[pos, 1]
        month_val = float(t_b[i]) if i < len(t_b) else None
        plt.scatter([x], [y], s=110, edgecolors='k', facecolors='none')
        label_text = f"{int(month_val)}m" if month_val is not None else f"v{i+1}"
        plt.annotate(label_text, (x, y), textcoords="offset points", xytext=(6, 3), fontsize=9)

    plt.title(f"Patient idx={idx} continuous trajectory (PCA 2D)")
    plt.xlabel("PCA1")
    plt.ylabel("PCA2")
    plt.grid(alpha=0.3)
    plt.legend(loc="best")
    out_path = os.path.join(RESULTS_DIR, f"trajectory_patient_{idx}.png")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.show()
    print("Saved trajectory plot ->", out_path)

print("Done. Plots saved in:", RESULTS_DIR)
