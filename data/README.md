# Dataset Preparation

This repository does not host raw or pre-extracted multimodal datasets due to file size limits and dataset licensing terms.

## 1. Supported Datasets
- **CMU-MOSI**: `unaligned_50.pkl` (2,199 video segments; Text: 768d BERT, Audio: 5d COVAREP, Vision: 20d Facet)
- **CMU-MOSEI**: `train.npz`, `valid.npz`, `test.npz` (23,453 video segments; Text: 768d BERT, Audio: 74d COVAREP, Vision: 35d Facet)

## 2. Download Links
- **Preprocessed Datasets (Google Drive)**: [Download CMU-MOSI & CMU-MOSEI](https://drive.google.com/drive/folders/1yFpPQrDcBzgVyGQQrdXf1ujJ2tEbZi4R?usp=sharing)
- **Official SDK**: [CMU-MultimodalSDK](https://github.com)

## 3. Directory Setup (Google Colab / Local)
Download the `CMU-MOSI` and `CMU-MOSEI` folders from the Google Drive link above, place them in your Google Drive (or local directory), and verify the file paths in `src/config.py`:

```python
DATASET_CONFIGS = {
    "CMU-MOSI": {
        "path": "/content/drive/MyDrive/CMU-MOSI/Processed/Processed/unaligned_50.pkl",
        "dims": (768, 5, 20),
        "bert_name": "bert-base-uncased"
    },
    "CMU-MOSEI": {
        "path": "/content/drive/MyDrive/CMU-MOSIE/compact_data",
        "dims": (768, 74, 35),
        "bert_name": "bert-base-uncased"
    }
}
```
