# Multimodal Sentiment Analysis with Contrastive Chain-of-Thought Reasoning

[![Python 3.10+](https://shields.io)](https://python.org)
[![PyTorch](https://shields.io)](https://pytorch.org)
[![LLM](https://shields.io)](https://huggingface.co)
[![Datasets](https://shields.io)](#experimental-results)

Official modular implementation comparing 8 multimodal sentiment models across **CMU-MOSI** and **CMU-MOSEI**.

---

## Repository Structure
```text
Multimodal-Sentiment-CoT/
├── config.py
├── requirements.txt
├── src/
│   ├── dataset.py
│   ├── metrics.py
│   └── models.py
├── scripts/
│   ├── 01_train_baselines.py
│   ├── 02_train_neural_cot.py
│   ├── 03_run_qwen_cot.py
│   ├── 04_eval_and_plot.py
│   ├── 05_ablation_robust.py
│   ├── 06_efficiency_selective_cot.py
│   └── 07_case_studies.py
├── data/
└── results/
    ├── result-stat.md
    ├── mosi/
    └── mosei/
```

---

## Experimental Results

## Part I: CMU-MOSI Benchmark (Unaligned Test Set)

### 1.1 Main Results (CMU-MOSI)

| Category | Model | Has0 Acc-2 | Has0 F1 | Non0 Acc-2 | Non0 F1 | Precision | Recall | MAE ↓ | Corr ↑ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Text-based | `BERT` (Text-Only) | 78.43 | 75.82 | 79.73 | 76.54 | 76.07 | 75.57 | 0.90 | 0.70 |
| Reasoning-enhanced | `Qwen2.5-7B` (Text-Only CoT) | 86.88 | 83.87 | 88.87 | 85.66 | 93.23 | 76.22 | 0.74 | 0.82 |
| Conventional Fusion | `EF-DNN` (Early Fusion) | 79.01 | 75.59 | 80.03 | 75.87 | 78.80 | 72.64 | 0.89 | 0.69 |
| Conventional Fusion | `LF-DNN` (Late Fusion) | 77.26 | 73.47 | 78.66 | 74.26 | 76.87 | 70.36 | 0.96 | 0.65 |
| Reasoning-enhanced | Early Fusion + Multi-Step CoT | 79.74 | 75.83 | 81.55 | 77.30 | 81.34 | 71.01 | 0.90 | 0.68 |
| Reasoning-enhanced | `PEAR-CoT` + `CMFF` (Late Fusion) | 79.88 | 74.91 | 82.01 | 76.86 | 84.77 | 67.10 | 0.93 | 0.69 |
| Advanced Fusion | `CENET` (Hybrid Fusion) | 82.51 | 79.73 | 84.30 | 81.24 | 82.81 | 76.87 | 0.74 | 0.78 |
| **Proposed Framework** | **Proposed (Four-Stage CoT)** | **87.03** | **84.08** | **89.33** | **86.49** | **93.25** | **76.55** | **0.66** | **0.84** |

### 1.2 Ablation Studies (CMU-MOSI)

| Configuration | Has0 Acc-2 | Has0 F1 | Non0 Acc-2 | Non0 F1 | MAE ↓ | Corr ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| B1: Text Only | 78.43 | 75.82 | 79.73 | 76.54 | 0.90 | 0.70 |
| B2: Text + Audio | 78.57 | 76.63 | 79.42 | 76.76 | 0.94 | 0.69 |
| B3: Text + Vision | 80.61 | 76.95 | 82.01 | 77.82 | 0.86 | 0.70 |
| B4: Early Fusion (Text + Audio + Vision) | 79.01 | 75.59 | 80.03 | 75.87 | 0.89 | 0.69 |
| B5: Stage 1 + Cross-Modal Fusion (CENET) | 82.51 | 79.73 | 84.30 | 81.24 | 0.74 | 0.78 |
| B6: Stage 1 + Stage 2 + CoT (Direct Stage 3 Output) | 86.88 | 83.87 | 88.87 | 85.66 | 0.74 | 0.82 |
| B7: Full Framework w/o Reasoning Integration | 81.34 | 79.15 | 82.77 | 80.14 | 0.77 | 0.78 |
| **Proposed: Complete Four-Stage Framework** | **87.03** | **84.08** | **89.33** | **86.49** | **0.66** | **0.84** |

### 1.3 Robustness Analysis (CMU-MOSI)

| Condition | CENET Has0 Acc | Ours Has0 Acc | Gain (Has0) | CENET Non0 Acc | Ours Non0 Acc | CENET MAE ↓ | Ours MAE ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1. Clean Test Set (Standard) | 82.51 | **87.03** | **+4.52** | 84.30 | **89.33** | 0.74 | **0.66** |
| 2. Noisy Audio (Gaussian SNR ~10dB) | 80.32 | **86.88** | **+6.56** | 82.01 | **89.18** | 0.84 | **0.68** |
| 3. Visual Occlusion (50% Frame Mask) | 81.49 | **87.03** | **+5.54** | 83.23 | **89.33** | 0.79 | **0.67** |
| 4. Missing Audio Modality (Audio = 0) | 80.90 | **86.88** | **+5.98** | 82.62 | **89.18** | 0.79 | **0.66** |
| 5. Missing Visual Modality (Vision = 0) | 80.61 | **86.88** | **+6.27** | 82.32 | **89.33** | 0.79 | **0.66** |
| 6. Cross-Modal Conflict Subset | 45.70 | **66.23** | **+20.53** | 45.07 | **68.31** | 1.44 | **1.10** |

---

## Part II: CMU-MOSEI Benchmark (Unaligned Test Set)

### 2.1 Main Results (CMU-MOSEI)

| Category | Model | Has0 Acc-2 | Has0 F1 | Non0 Acc-2 | Non0 F1 | Precision | Recall | MAE ↓ | Corr ↑ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Text-based | `BERT` (Text-Only) | 80.75 | 85.75 | 83.98 | 87.24 | - | - | 0.57 | 0.73 |
| Reasoning-enhanced | `Qwen2.5-7B` (Text-Only CoT) | 81.13 | 85.91 | 76.75 | 79.18 | 91.50 | 80.96 | 0.98 | 0.67 |
| Conventional Fusion | `EF-DNN` (Early Fusion) | 81.73 | 86.75 | 84.45 | 87.87 | 89.47 | 84.19 | 0.59 | 0.72 |
| Conventional Fusion | `LF-DNN` (Late Fusion) | 80.90 | 86.12 | 83.90 | 87.46 | 89.00 | 83.41 | 0.58 | 0.73 |
| Reasoning-enhanced | Early Fusion + Multi-Step CoT | 83.34 | 88.21 | 84.59 | 88.21 | 88.67 | 87.76 | 0.56 | 0.74 |
| Reasoning-enhanced | `PEAR-CoT` + `CMFF` (Late Fusion) | 83.47 | 88.44 | 84.53 | 88.34 | 87.88 | 89.00 | 0.56 | 0.74 |
| Advanced Fusion | `CENET` (Hybrid Fusion) | 81.35 | 86.25 | 85.09 | 88.21 | 90.53 | 82.35 | 0.56 | 0.75 |
| **Proposed Framework** | **Proposed (Four-Stage CoT)** | **83.71** | **88.78** | **85.09** | **88.21** | **86.89** | **90.75** | **0.56** | **0.75** |

### 2.2 Ablation Studies (CMU-MOSEI)

| Variant | Configuration | Has0 Acc-2 | Has0 F1 | Non0 Acc-2 | Non0 F1 | MAE ↓ | Corr ↑ | Precision | Recall |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| B1 | Text-Only Backbone (`BERT`) | 80.75 | 85.75 | 83.98 | 87.24 | 0.57 | 0.73 | 89.20 | 84.50 |
| B2 | Text + Audio (w/o Visual) | 82.16 | 87.22 | 84.23 | 87.84 | 0.58 | 0.72 | 89.20 | 84.50 |
| B3 | Text + Vision (w/o Audio) | 82.64 | 87.61 | 84.56 | 88.13 | 0.58 | 0.72 | 89.20 | 84.50 |
| B4 | Text + Audio + Vision (Early Fusion) | 81.31 | 86.38 | 83.96 | 87.42 | 0.58 | 0.72 | 89.20 | 84.50 |
| B5 | Stage 1 + Cross-Modal Fusion (`CENET`) | 81.50 | 86.38 | 85.09 | 88.22 | 0.56 | 0.75 | 90.50 | 82.62 |
| B6 | Stage 1 + Stage 2 + CoT (Uncalibrated) | 79.87 | 84.88 | 84.78 | 87.82 | 0.57 | 0.75 | 90.95 | 79.57 |
| B7 | Full Framework (w/o Reasoning Integration) | 83.04 | 87.95 | 85.14 | 88.65 | 0.57 | 0.75 | 88.77 | 87.16 |
| **Proposed** | **Complete Four-Stage Framework (Ours)** | **83.52** | **88.60** | **84.12** | **88.16** | **0.60** | **0.75** | **87.09** | **90.15** |

### 2.3 Robustness Analysis (CMU-MOSEI)

| Scenario | Samples | CENET Acc-2 | Proposed Acc-2 | Gain (Acc-2) | CENET F1 | Proposed F1 | CENET MAE ↓ | Proposed MAE ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1. Clean Multimodal Input | 4659 | 81.35 | **83.71** | **+2.36** | 86.25 | **88.78** | 0.56 | **0.56** |
| 2. Noisy Text (25% ASR Token Mask) | 4659 | 80.47 | 79.20 | -1.27 | 86.20 | **86.98** | 0.66 | **0.66** |
| 3. Noisy Acoustic Signals (SNR-L) | 4659 | 81.46 | **83.73** | **+2.27** | 86.33 | **88.80** | 0.56 | **0.56** |
| 4. Partially Occluded Vision (50%) | 4659 | 81.46 | **83.64** | **+2.18** | 86.35 | **88.75** | 0.56 | **0.56** |
| 5. Missing Audio Modality | 4659 | 81.48 | **83.69** | **+2.21** | 86.34 | **88.75** | 0.56 | **0.56** |
| 6. Missing Visual Modality | 4659 | 81.41 | **83.62** | **+2.21** | 86.33 | **88.72** | 0.56 | **0.56** |
| 7. Cross-Modal Conflict Subset | 1605 | 68.97 | **73.83** | **+4.86** | 77.18 | **83.37** | 0.52 | **0.52** |

> Additional efficiency benchmarks, case studies, and publication figures are stored in [`results/result-stat.md`](results/result-stat.md), [`results/mosi/`](results/mosi/), and [`results/mosei/`](results/mosei/).

---

## Quick Start
```bash
pip install -r requirements.txt
python scripts/04_eval_and_plot.py --dataset mosi
python scripts/04_eval_and_plot.py --dataset mosei
```
