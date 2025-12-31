# MV-CDE-Former

This is the implementation of the paper: **"MV-CDE-Former: A Continuous-Time Multi-View Transformer for Longitudinal Alzheimer's Prognosis"**

## Introduction

This paper introduces **MV-CDE-Former**, a novel hybrid deep learning framework designed to predict the specific future diagnostic status (Cognitively Normal, Mild Cognitive Impairment, or AD) at 6, 12, and 24-month horizons using only longitudinal structural MRI (sMRI).

Longitudinal sMRI analysis often faces challenges like inconsistent time gaps between scans and the difficulty of fusing anatomical information from different views. Existing methods often simplify the problem by assuming regular sampling or focusing only on binary classification. MV-CDE-Former addresses these by combining Multi-View CNNs (MV-CNNs) for spatial features, Neural Controlled Differential Equations (NCDEs) for continuous-time dynamics, and Transformers for temporal aggregation. Our model achieves 92.25% accuracy on the ADNI1 cohort.

## Architectural Diagram

![Architecture Diagram](figures/MV-CDE-Former_architectural_diagram.drawio.png)

## How to use

### Environment

The code is tested on:
* Python 3.9+
* PyTorch 2.5.1
* torchvision 0.20.1
* torchcde 0.2.5
* CUDA 12.1

Create a virtual environment and activate it:

```bash
conda create -n mv-cde python=3.9
conda activate mv-cde
```
### Install Dependencies
First, ensure you have the correct PyTorch version for your CUDA:


```bash
pip install torch>=2.5.1 torchvision>=0.20.1 --index-url https://download.pytorch.org/whl/cu121
```
Then install the remaining requirements:


```bash
pip install -r requirements.txt
```
Note: If torchcde installation fails via pip, install it via git: pip install git+https://github.com/patrick-kidger/torchcde.git

### Data Preparation
* This project uses data from the Alzheimer's Disease Neuroimaging Initiative (ADNI).

* Download ADNI1 Screening 1.5T MRI scans from [adni.loni.usc.edu](https://adni.loni.usc.edu/).

* Organize your raw .nii files and metadata CSVs.

* Run the preprocessing pipeline:

### Step 1: Filter the cohort
```bash
python -m src.data.cohort_selection
```

### Step 2: Data Preprocessing 
```bash
python -m src.data.finalize_dataset_multiview
```

### Train
To train the MV-CDE-Former from scratch, run the following command. The args can be modified in train.py.

```bash
python train.py --epochs 40 --batch_size 8 --device cuda
```

### Reproduce Ablation Studies
Run the rigorous comparison between MV-CDE-Former and baseline variants:

```bash
python run_ablation.py
```
### Test & Analysis
We provide analysis tools to evaluate and test the clinical utility of our model and visualize trajectories:

### Clinical Utility Analysis 
```bash
python analysis/converter_accuracy.py
```

### t-SNE Visualization
```bash
python analysis/tsne.py
```

### Patient Trajectories
```bash
python analysis/visualize_trajectories.py
```

### Stress Test 
```bash
python analysis/stress_test.py
```

### Acknowledgements
Our work is inspired by Neural CDEs and adapts components from standard ResNet and Transformer implementations. We thank the ADNI investigators for providing the data used in this study.
