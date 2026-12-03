# Multimodal Sentiment Analysis with Contrastive Chain-of-Thought Reasoning

[![Python 3.10+](https://shields.io)](https://python.org)
[![PyTorch](https://shields.io)](https://pytorch.org)
[![LLM](https://shields.io)](https://huggingface.co)
[![Datasets](https://shields.io)](#experimental-results)

Official modular implementation comparing 6 multimodal sentiment architectures across **CMU-MOSI** and **CMU-MOSEI**:
1. Early Fusion (`EF-DNN`)
2. Late Fusion (`LF-DNN`)
3. Hybrid Fusion (`CENET`)
4. Early Fusion + Multi-Step CoT
5. Late Fusion + PEAR-CoT + CMFF
6. **Hybrid CENET + Contrastive CoT (`Qwen2.5-7B-Instruct`)**

---

## 📂 Repository Structure
```text
Multimodal-Sentiment-CoT/
├── config.py                        # Dataset configurations (MOSI & MOSEI) and paths
├── requirements.txt                 # Python dependencies
├── src/
│   ├── dataset.py                   # Data loaders and reproducibility seed utilities
│   ├── metrics.py                   # Standard evaluation metrics (Has0, Non0, MAE, Corr)
│   └── models.py                    # Neural architectures with dynamic modality dimensions
├── scripts/
│   ├── 01_train_baselines.py        # Train EF-DNN, LF-DNN, and CENET
│   ├── 02_train_neural_cot.py       # Train EarlyFusionCoT and PEAR-CoT-CMFF
│   ├── 03_run_qwen_cot.py           # Run Qwen2.5-7B Contrastive CoT & grid search
│   ├── 04_eval_and_plot.py          # Generate main metric tables and publication figures
│   ├── 05_ablation_robust.py        # Generate ablation and robustness tables
│   ├── 06_efficiency_selective_cot.py # Evaluate inference latency, VRAM & selective CoT
│   └── 07_case_studies.py           # Extract qualitative CoT reasoning case studies
├── data/                            # Place preprocessed feature files (unaligned_50.pkl)
└── results/                         # Precomputed predictions (.npz), tables, and figures
    ├── result-stat.md               # Consolidated benchmark summary
    ├── mosi/                        # CMU-MOSI tables, predictions, and figures
    └── mosei/                       # CMU-MOSEI tables, predictions, and figures
```

---

## 📊 Experimental Results

### 1. CMU-MOSI (Unaligned Test Set)

| Model | Has0 Acc-2 | Has0 F1 | Non0 Acc-2 | Non0 F1 | MAE ↓ | Corr ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Early Fusion (`EF-DNN`) | 79.01 | 75.59 | 80.03 | 75.87 | 0.8873 | 0.6946 |
| Early Fusion + CoT | 79.74 | 75.83 | 81.55 | 77.30 | 0.9032 | 0.6823 |
| Late Fusion (`LF-DNN`) | 77.26 | 73.47 | 78.66 | 74.26 | 0.9644 | 0.6513 |
| Late Fusion + CoT | 79.88 | 74.91 | 82.01 | 76.86 | 0.9277 | 0.6895 |
| Hybrid Fusion (`CENET`) | 82.51 | 79.73 | 84.30 | 81.24 | 0.7415 | 0.7813 |
| **Hybrid CENET + CoT (Ours)** | **87.03** | **84.08** | **89.33** | **86.49** | **0.6614** | **0.8413** |

### 2. CMU-MOSEI (Unaligned Test Set)
*(Copy số liệu từ file `results/mosei/tables/table2_main_results_mosei.csv` điền vào bảng này)*

| Model | Has0 Acc-2 | Has0 F1 | Non0 Acc-2 | Non0 F1 | MAE ↓ | Corr ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Early Fusion (`EF-DNN`) | --.-- | --.-- | --.-- | --.-- | -.---- | -.---- |
| Early Fusion + CoT | --.-- | --.-- | --.-- | --.-- | -.---- | -.---- |
| Late Fusion (`LF-DNN`) | --.-- | --.-- | --.-- | --.-- | -.---- | -.---- |
| Late Fusion + CoT | --.-- | --.-- | --.-- | --.-- | -.---- | -.---- |
| Hybrid Fusion (`CENET`) | --.-- | --.-- | --.-- | --.-- | -.---- | -.---- |
| **Hybrid CENET + CoT (Ours)** | **--.--** | **--.--** | **--.--** | **--.--** | **-.----** | **-.----** |

> Full Ablation Studies, Robustness Analysis, Computational Efficiency, and Qualitative Case Studies are available in [`results/result-stat.md`](results/result-stat.md), [`results/mosi/tables/`](results/mosi/tables/), and [`results/mosei/tables/`](results/mosei/tables/).

---

## 📈 Visual Analysis

### CMU-MOSI Performance (Acc-2 & F1-Score)
<p align="center">
  <img src="results/mosi/figures/acc2_comparison_mosi.png" width="48%" />
  <img src="results/mosi/figures/f1_comparison_mosi.png" width="48%" />
</p>

### CMU-MOSEI Performance (Acc-2 & F1-Score)
<p align="center">
  <img src="results/mosei/figures/acc2_comparison_mosei.png" width="48%" />
  <img src="results/mosei/figures/f1_comparison_mosei.png" width="48%" />
</p>

---

## 🚀 Quick Start
1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Evaluate & Generate Figures from Precomputed `.npz`:**
   ```bash
   python scripts/04_eval_and_plot.py --dataset mosi
   python scripts/04_eval_and_plot.py --dataset mosei
   ```
3. **Full Training & Inference Pipeline (Optional):**
   Place `unaligned_50.pkl` into `./data/mosi/` or `./data/mosei/`, then run:
   ```bash
   python scripts/01_train_baselines.py --dataset mosi
   python scripts/02_train_neural_cot.py --dataset mosi
   python scripts/03_run_qwen_cot.py --dataset mosi
   python scripts/04_eval_and_plot.py --dataset mosi
   python scripts/05_ablation_robust.py --dataset mosi
   python scripts/06_efficiency_selective_cot.py --dataset mosi
   python scripts/07_case_studies.py --dataset mosi
   ```
