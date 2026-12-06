# Multimodal Sentiment Analysis through Textual and Non-Verbal Information Fusion with Chain-of-Thought Reasoning

**`Python 3.10+`** • **`PyTorch 2.1+`** • **`License: MIT`**

## Abstract

Multimodal Sentiment Analysis (MSA) aims to infer human affective states by integrating textual, acoustic, and visual cues. However, conventional fusion networks rely on implicit vector aggregation and struggle to resolve semantic contradictions such as sarcasm, whereas Large Language Models (LLMs) often lose fine-grained non-verbal temporal dynamics or incur prohibitive latency in regression tasks. In this study, we systematically investigate the integration of multi-source fusion architectures with Chain-of-Thought (CoT) reasoning across Early, Late, and Hybrid fusion paradigms. Specifically, we propose a four-stage framework (**Hybrid CENET + CoT**) that injects acoustic and visual representations into intermediate Transformer layers of BERT via Cross-Modal Enhancement and leverages **Qwen2.5-7B-Instruct** to perform structured, step-by-step multimodal evidence verification and sentiment calibration. Extensive experiments on two benchmark datasets, unaligned **CMU-MOSI** and large-scale **CMU-MOSEI**, demonstrate that CoT reasoning consistently improves predictive performance across all fusion paradigms. Our proposed framework surpasses standalone fusion baselines, achieving binary accuracies (`Has0_Acc2`) of **85.13%** on CMU-MOSI and **84.07%** on CMU-MOSEI, while maintaining strong robustness under noisy and missing-modality conditions.

## Usage

```bash
git clone https://github.com
cd Multimodal-Sentiment-CoT
pip install -r requirements.txt
python src/main.py --dataset CMU-MOSI --step all
```

## Citation

If you find this code or our paper useful in your research, please cite:

```bibtex
@misc{Nguyen2026MultimodalCoT,
  title={Multimodal Sentiment Analysis through Textual and Non-Verbal Information Fusion with Chain-of-Thought Reasoning},
  author={Nguyen, Van-An},
  year={2026},
  url={[https://github.com](https://github.com/nguyenvananmt9/Multimodal-Sentiment-CoT)}
}
```
