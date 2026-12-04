# Four-Stage Contrastive CoT Reasoning

![Python](https://shields.io)
![PyTorch](https://shields.io)
![License](https://shields.io)

## Abstract

This repository provides a PyTorch framework for multimodal sentiment analysis on CMU-MOSI and CMU-MOSEI. It integrates cross-modal representation learning (Hybrid CENET) with 4-bit Qwen2.5-7B contrastive reasoning and threshold calibration.

## Usage

```bash
git clone https://github.com
cd Multimodal-Sentiment-CoT
pip install -r requirements.txt
python src/main.py --dataset CMU-MOSI --step all
```

## Citation

If you find this code useful in your research, please cite:

```bibtex
@misc{Nguyen2026MultimodalCoT,
  title={Four-Stage Contrastive Chain-of-Thought Reasoning for Multimodal Sentiment Analysis},
  author={Van-An Nguyen},
  year={2026},
  url={https://github.com}
}
```
