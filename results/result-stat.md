# Experimental Results Summary (CMU-MOSI & CMU-MOSEI)

## 1. Main Results on CMU-MOSI (Test Set)

| Model | Has0_acc_2 | Has0_F1 | Non0_acc_2 | Non0_F1 | MAE | Corr | Data Setting |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Early Fusion (EF-DNN) | 79.01 | 75.59 | 80.03 | 75.87 | 0.8873 | 0.6946 | Unaligned |
| Early Fusion + CoT | 79.74 | 75.83 | 81.55 | 77.30 | 0.9032 | 0.6823 | Unaligned |
| Late Fusion (LF-DNN) | 77.26 | 73.47 | 78.66 | 74.26 | 0.9644 | 0.6513 | Unaligned |
| Late Fusion + CoT | 79.88 | 74.91 | 82.01 | 76.86 | 0.9277 | 0.6895 | Unaligned |
| Hybrid CENET | 82.51 | 79.73 | 84.30 | 81.24 | 0.7415 | 0.7813 | Unaligned |
| **Hybrid CENET + CoT (Ours)** | **87.03** | **84.08** | **89.33** | **86.49** | **0.6614** | **0.8413** | **Unaligned** |

## 2. Qualitative Case Studies (CMU-MOSI)

| Category | Sample ID | Text Utterance | CENET Raw | Qwen CoT Score | Final Pred | Ground Truth |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| **Negated Polarity & Irony** | `395` | *"and his performance is campy and comes off as an army cheerleader some of the time"* | `+1.17` | `-2.00` | **`-0.95`** | `-2.00` |
| **Conflicting Modalities** | `43` | *"and oh oh my gosh i was blown away"* | `-1.69` | `+2.80` | **`+0.99`** | `+2.80` |
| **Emotional Ambiguity** | `448` | *"he looked awesome while he did it but yeah ok so let all the girls who want all disagree..."* | `+2.37` | `0.00` | **`+0.11`** | `0.00` |
