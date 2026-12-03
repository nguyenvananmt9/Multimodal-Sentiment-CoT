# Multimodal Sentiment Analysis with Contrastive Chain-of-Thought Reasoning

Official modular implementation comparing 6 multimodal sentiment architectures across **CMU-MOSI** and **CMU-MOSEI**:
1. Early Fusion (`EF-DNN`)
2. Late Fusion (`LF-DNN`)
3. Hybrid Fusion (`CENET`)
4. Early Fusion + Multi-Step CoT
5. Late Fusion + PEAR-CoT + CMFF
6. **Hybrid CENET + Contrastive CoT (`Qwen2.5-7B-Instruct`)**

## Repository Structure
```text
Multimodal-Sentiment-CoT/
├── config.py                  # Dataset configurations (MOSI & MOSEI) and paths
├── requirements.txt           # Python dependencies
├── src/
│   ├── dataset.py             # Data loaders and reproducibility seed utilities
│   ├── metrics.py             # Standard evaluation metrics (Has0, Non0, MAE, Corr)
│   └── models.py              # Neural architectures with dynamic modality dimensions
├── scripts/
│   ├── 01_train_baselines.py  # Train EF-DNN, LF-DNN, and CENET
│   ├── 02_train_neural_cot.py # Train EarlyFusionCoT and PEAR-CoT-CMFF
│   ├── 03_run_qwen_cot.py     # Run Qwen2.5-7B Contrastive CoT & grid search
│   ├── 04_eval_and_plot.py    # Generate main metric tables and publication figures
│   └── 05_ablation_robust.py  # Generate ablation, robustness, and case study tables
├── data/                      # Place preprocessed feature files (unaligned_50.pkl)
└── results/                   # Precomputed predictions (.npz), tables, and figures
```

## Quick Start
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
   ```
