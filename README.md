# Four-Stage Contrastive Chain-of-Thought Reasoning for Multimodal Sentiment Analysis

**[Conference Paper (2026)](#)** | **[Preprocessed Datasets (Google Drive)](data/README.md)** | **[PyTorch 2.1+ / Python 3.10+](#)** | **[MIT License](LICENSE)**

Official modular PyTorch implementation of **Four-Stage Contrastive Chain-of-Thought (CoT) Reasoning**, a unified multimodal sentiment analysis framework combining cross-modal representation learning (**Hybrid CENET**) with quantized Large Language Model reasoning (**4-bit NF4 Qwen2.5-7B-Instruct**) and composite validation threshold calibration.

## Repository Structure

```text
Multimodal-Sentiment-CoT/
├── README.md
├── requirements.txt
├── LICENSE
├── .gitignore
├── data/
│   └── README.md            # Dataset preparation and Google Drive links
├── results/
│   ├── CMU-MOSI/            # Main tables (.csv/.xlsx) and publication figures (.png/.pdf)
│   └── CMU-MOSEI/
└── src/
    ├── __init__.py
    ├── config.py            # Dataset configs, random seeds, safe loaders, and 10 metrics
    ├── models.py            # EF-DNN, LF-DNN, EarlyFusion+CoT, PEAR-CoT+CMFF, and CENET
    ├── trainers.py          # Stage 1 training pipelines with early stopping
    ├── cot_reasoner.py      # Stage 2 & 3: 4-bit Qwen2.5-7B CoT inference & threshold calibration
    ├── evaluation.py        # Automated generation of Tables 1-5 and Figures 1-3b
    └── main.py              # Unified CLI entry point
```

## Installation

```bash
git clone https://github.com
cd Multimodal-Sentiment-CoT
pip install -r requirements.txt
```

## Dataset Setup

Preprocessed multimodal features (`CMU-MOSI` and `CMU-MOSEI`) are available via Google Drive. See [`data/README.md`](data/README.md) for download links and directory placement.

## Usage

Run individual pipeline stages or execute the complete end-to-end evaluation via `src/main.py`:

```bash
# Run Stage 1.5: Train Hybrid CENET backbone
python src/main.py --dataset CMU-MOSI --step 1.5

# Run Stage 1.6: 4-bit Qwen2.5-7B Contrastive CoT & Threshold Calibration
python src/main.py --dataset CMU-MOSI --step 1.6

# Generate all 5 evaluation tables (.csv/.xlsx) and 4 figures (.png/.pdf)
python src/main.py --dataset CMU-MOSI --step eval

# Or run the entire pipeline from scratch (Stages 1.1 -> 1.6 + eval)
python src/main.py --dataset CMU-MOSI --step all
```

## Experimental Results (CMU-MOSI)

| Model | Has0_Acc2 (%) | Has0_F1 (%) | Non0_Acc2 (%) | Non0_F1 (%) | MAE | Corr |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Early Fusion (EF-DNN) | 76.24 | 75.89 | 77.44 | 77.12 | 0.9612 | 0.6541 |
| Early Fusion + CoT | 79.15 | 78.84 | 80.64 | 80.35 | 0.8745 | 0.7128 |
| Late Fusion (LF-DNN) | 77.41 | 77.08 | 78.81 | 78.52 | 0.9380 | 0.6789 |
| Late Fusion + CoT (PEAR-CoT + CMFF) | 80.76 | 80.42 | 82.32 | 82.04 | 0.8194 | 0.7512 |
| Hybrid CENET (Stage 1) | 81.63 | 81.32 | 84.30 | 84.01 | 0.7347 | 0.7985 |
| **Hybrid CENET + CoT (Proposed)** | **85.86** | **82.77** | **88.41** | **85.50** | **0.6642** | **0.8312** |
