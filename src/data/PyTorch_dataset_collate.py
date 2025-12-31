import os
import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
from collections import Counter

def viscode_to_months(viscode: str) -> int:
    if viscode == "bl": return 0
    if isinstance(viscode, str) and viscode.startswith("m"):
        try: return int(viscode[1:])
        except: return -1
    return -1

def pil_to_np(img_pil):
    return np.array(img_pil).astype(np.float32)

def zscore_normalize(img_np, eps=1e-8):
    m = img_np.mean()
    s = img_np.std()
    return (img_np - m) / (s + eps)

def percentile_stretch(img_np, p_low=1, p_high=99):
    low = np.percentile(img_np, p_low)
    high = np.percentile(img_np, p_high)
    if high - low < 1e-6:
        return img_np.astype(np.float32)
    out = (img_np - low) / (high - low)
    out = np.clip(out, 0.0, 1.0) * 255.0
    return out.astype(np.float32)

def add_light_gaussian_noise(img_np, sigma=0.005):
    noise = np.random.normal(0.0, sigma * (img_np.max() - img_np.min() + 1e-8), img_np.shape)
    return (img_np + noise).astype(np.float32)

DEFAULT_OUTPUT_SIZE = (256, 256)

def light_preprocess_pil(img_pil, output_size=DEFAULT_OUTPUT_SIZE):
    return img_pil.resize(output_size, resample=Image.BILINEAR)

class AlzheimerDataset(Dataset):

    def __init__(self, csv_path, root_dir, horizons=(6,12,24), min_hist=2,
                 train=True, output_size=DEFAULT_OUTPUT_SIZE, apply_augment=False, noise_sigma=0.005):
        self.root_dir = root_dir
        self.horizons = horizons
        self.min_hist = min_hist
        self.train = train
        self.output_size = output_size
        self.apply_augment = apply_augment and train
        self.noise_sigma = noise_sigma

        df = pd.read_csv(csv_path)

        self.index = {}
        for _, row in df.iterrows():
            subj = str(row["Subject"]).strip()
            viscode = str(row["VISCODE2"]).strip().lower()
            month = viscode_to_months(viscode)
            diag = int(row["DIAGNOSIS"])
            visit_folder = os.path.join(root_dir, subj, viscode)
            if not os.path.isdir(visit_folder):
                continue
            if subj not in self.index:
                self.index[subj] = []
            self.index[subj].append((month, visit_folder, diag))

        for subj in self.index:
            self.index[subj] = sorted(self.index[subj], key=lambda x: x[0])

        self.samples = []
        for subj, visits in self.index.items():
            for end in range(self.min_hist, len(visits)):
                history = visits[:end]
                last_m = history[-1][0]
                for H in self.horizons:
                    target_m = last_m + H
                    future = [v for v in visits if v[0] == target_m]
                    if len(future) == 0:
                        continue
                    hist_folders = [vf for m,vf,d in history]
                    hist_months = [m for m,_,_ in history]
                    hist_diags = [d for _,_,d in history]
                    target_diag = future[0][2]
                    self.samples.append({
                        "hist_folders": hist_folders,
                        "hist_months": hist_months,
                        "hist_diags": hist_diags,
                        "target_diag": target_diag,
                        "subject": subj,
                        "horizon": H
                    })

        label_counts = Counter([s["target_diag"] for s in self.samples])
        horizon_counts = Counter([s["horizon"] for s in self.samples])
        print(f"[INFO] Built dataset with {len(self.samples)} history→future samples from {len(self.index)} patients.")
        print(f"[INFO] Target label distribution: CN={label_counts.get(1,0)}, MCI={label_counts.get(2,0)}, AD={label_counts.get(3,0)}")
        print(f"[INFO] Horizon distribution: {dict(horizon_counts)}")

    def __len__(self):
        return len(self.samples)

    def _find_view_paths(self, visit_folder):

        axial = os.path.join(visit_folder, "axial.png")
        coronal = os.path.join(visit_folder, "coronal.png")
        sagittal = os.path.join(visit_folder, "sagittal.png")
        single = os.path.join(visit_folder, "slice_100.png")

        if os.path.exists(axial) and os.path.exists(coronal) and os.path.exists(sagittal):
            return axial, coronal, sagittal
        if os.path.exists(single):
            return single, single, single

        found = []
        for p in (axial, coronal, sagittal):
            found.append(p if os.path.exists(p) else None)
        if any(found):
            first = next((p for p in found if p is not None), None)
            filled = [p if p is not None else first for p in found]
            return tuple(filled)
        return None

    def preprocess_view(self, img_path):

        img_pil = Image.open(img_path).convert("L")
        img_pil = light_preprocess_pil(img_pil, output_size=self.output_size)
        img_np = pil_to_np(img_pil).astype(np.float32)
        img_np = percentile_stretch(img_np, p_low=1, p_high=99)
        if self.apply_augment:
            img_np = add_light_gaussian_noise(img_np, sigma=self.noise_sigma)
        img_np = zscore_normalize(img_np)
        return img_np

    def __getitem__(self, idx):
        s = self.samples[idx]
        visit_folders = s["hist_folders"]
        imgs_per_visit = []
        for vf in visit_folders:
            vpaths = self._find_view_paths(vf)
            if vpaths is None:
                blank = np.zeros(self.output_size, dtype=np.float32)
                visit_arr = np.stack([zscore_normalize(blank)]*3, axis=0)  
            else:
                axial_p, coronal_p, sagittal_p = vpaths
                axial_np = self.preprocess_view(axial_p)
                coronal_np = self.preprocess_view(coronal_p)
                sagittal_np = self.preprocess_view(sagittal_p)
                visit_arr = np.stack([axial_np, coronal_np, sagittal_np], axis=0)
            imgs_per_visit.append(torch.from_numpy(visit_arr).float())  
        imgs = torch.stack(imgs_per_visit, dim=0)  

        return {
            "imgs": imgs,
            "months": torch.tensor(s["hist_months"], dtype=torch.float32),
            "seq_labels": torch.tensor(s["hist_diags"], dtype=torch.long),
            "target_diag": torch.tensor(s["target_diag"], dtype=torch.long),
            "subject": s["subject"],
            "horizon": torch.tensor(s["horizon"], dtype=torch.float32)
        }

def collate_fn(batch):
    B = len(batch)
    T_max = max(x["imgs"].shape[0] for x in batch)
    C, H, W = batch[0]["imgs"].shape[1:]  

    imgs = torch.zeros(B, T_max, C, H, W, dtype=torch.float32)
    months = torch.full((B, T_max), fill_value=-1.0, dtype=torch.float32)
    mask = torch.zeros(B, T_max, dtype=torch.bool)
    seq_labels = torch.zeros(B, T_max, dtype=torch.long)
    target_diag = torch.zeros(B, dtype=torch.long)
    horizon = torch.zeros(B, dtype=torch.float32)
    subjects = []

    for i, x in enumerate(batch):
        T = x["imgs"].shape[0]
        imgs[i, :T] = x["imgs"]
        months[i, :T] = x["months"]
        seq_labels[i, :T] = x["seq_labels"]
        mask[i, :T] = 1
        target_diag[i] = x["target_diag"]
        horizon[i] = x["horizon"]
        subjects.append(x["subject"])

    return {
        "imgs": imgs,           
        "months": months,
        "mask": mask,
        "seq_labels": seq_labels,
        "target_diag": target_diag,
        "horizon": horizon,
        "subjects": subjects
    }

def _to_display_rgb_from_channels(ch_arr):

    H, W = ch_arr.shape[1], ch_arr.shape[2]
    rgb = np.zeros((H, W, 3), dtype=np.float32)
    for c in range(3):
        ch = ch_arr[c]
        mn, mx = ch.min(), ch.max()
        if mx - mn > 1e-6:
            rgb[:, :, c] = (ch - mn) / (mx - mn)
        else:
            rgb[:, :, c] = 0.0
    return rgb

def visualize_patient_history_before_after(batch, idx=0, raw_root=None):

    imgs = batch["imgs"][idx]         
    months = batch["months"][idx]
    mask = batch["mask"][idx]
    seq_labels = batch["seq_labels"][idx]
    subject = batch["subjects"][idx]
    target_diag = batch["target_diag"][idx].item()
    horizon = batch["horizon"][idx].item()

    real_len = int(mask.sum().item())
    imgs = imgs[:real_len]  

    fig_rows = real_len
    fig_cols = 2  
    plt.figure(figsize=(fig_cols*4, fig_rows*3))

    for i in range(real_len):
        month = int(months[i].item())
        visit_folder = None
        if raw_root is not None:
            visit_folder = os.path.join(raw_root, subject, f"m{month:02d}" if month!=0 else "bl")
            if not os.path.isdir(visit_folder):
                subj_dir = os.path.join(raw_root, subject)
                if os.path.isdir(subj_dir):
                    for v in os.listdir(subj_dir):
                        if str(month) in v or (month==0 and 'bl' in v.lower()):
                            visit_folder = os.path.join(subj_dir, v)
                            break
                else:
                    visit_folder = None

        plt.subplot(fig_rows, fig_cols, i*fig_cols + 1)
        if visit_folder and os.path.isdir(visit_folder):
            files = []
            for name in ("axial.png", "coronal.png", "sagittal.png", "slice_100.png"):
                p = os.path.join(visit_folder, name)
                if os.path.exists(p):
                    files.append(p)
                    if len(files) == 3:
                        break
            if len(files) == 0:
                plt.text(0.5,0.5,"No raw images", ha="center")
            else:
                imgs_list = [np.array(Image.open(p).convert("L").resize((128,128))) for p in files]
                while len(imgs_list) < 3:
                    imgs_list.append(np.zeros_like(imgs_list[0]))
                strip = np.hstack(imgs_list)
                plt.imshow(strip, cmap="gray")
        else:
            plt.text(0.5,0.5,"Raw not available", ha="center")
        plt.title(f"Raw visit {i} month {int(month)}")
        plt.axis("off")

        plt.subplot(fig_rows, fig_cols, i*fig_cols + 2)
        proc = imgs[i].numpy()  # [3,H,W]
        rgb = _to_display_rgb_from_channels(proc)
        plt.imshow(rgb)
        plt.title(f"Processed visit {i}")
        plt.axis("off")

    plt.suptitle(f"{subject} history (Target {target_diag}, H+{int(horizon)}m)")
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    csv_path = r"C:\Users\Akshant Verma\Alzheimer's thesis\FINAL_DATASET_MV\master_metadata.csv"
    root_dir = r"C:\Users\Akshant Verma\Alzheimer's thesis\FINAL_DATASET_MV"

    ds = AlzheimerDataset(csv_path, root_dir, horizons=(6,12,24), min_hist=2, train=True,
                          output_size=DEFAULT_OUTPUT_SIZE, apply_augment=False)
    loader = DataLoader(ds, batch_size=2, shuffle=True, collate_fn=collate_fn)

    batch = next(iter(loader))
    print("Batch imgs shape:", batch["imgs"].shape)   
    print("Batch months:", batch["months"])
    print("Mask:", batch["mask"])
    print("Target diag:", batch["target_diag"])
    print("Horizon:", batch["horizon"])
    print("Subjects:", batch["subjects"])

    visualize_patient_history_before_after(batch, idx=0, raw_root=root_dir)
