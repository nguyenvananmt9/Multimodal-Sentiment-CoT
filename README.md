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

### 1. CMU-MOSI (Unaligned Test Set)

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

### 2. CMU-MOSEI (Unaligned Test Set)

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

> Additional tables (Ablation, Robustness, Efficiency, Case Studies) are stored in [`results/result-stat.md`](results/result-stat.md), [`results/mosi/tables/`](results/mosi/tables/), and [`results/mosei/tables/`](results/mosei/tables/).

---

## Visual Analysis

### CMU-MOSI Performance
<p align="center">
  <img src="results/mosi/figures/acc2_comparison_mosi.png" width="48%" />
  <img src="results/mosi/figures/f1_comparison_mosi.png" width="48%" />
</p>

### CMU-MOSEI Performance
<p align="center">
  <img src="results/mosei/figures/acc2_comparison_mosei.png" width="48%" />
  <img src="results/mosei/figures/f1_comparison_mosei.png" width="48%" />
</p>

---

## Quick Start
```bash
pip install -r requirements.txt
python scripts/04_eval_and_plot.py --dataset mosi
python scripts/04_eval_and_plot.py --dataset mosei
```
