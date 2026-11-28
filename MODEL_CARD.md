---
language:
- ur
license: apache-2.0
base_model: distilbert/distilbert-base-multilingual-cased
datasets:
- Aimlab/Sentiment-Analysis-Roman-Urdu
metrics:
- accuracy
pipeline_tag: text-classification
tags:
- sentiment-analysis
- roman-urdu
- distilbert
---

# Jazbaat: Roman Urdu Sentiment Model

`distilbert-base-multilingual-cased` fine-tuned to classify **Roman Urdu** (Urdu written in Latin letters) comments as **Negative**, **Neutral** or **Positive**.

## Labels

| id | label |
|---|---|
| 0 | Negative |
| 1 | Neutral |
| 2 | Positive |

## Results

Test accuracy: **78.27%** on 3,580 held-out comments (baseline for always predicting Neutral: 38.5%).

| Label | Precision | Recall | F1 |
|---|---|---|---|
| Negative | 0.74 | 0.68 | 0.71 |
| Neutral | 0.85 | 0.89 | 0.87 |
| Positive | 0.74 | 0.75 | 0.74 |

## Usage

```python
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

repo = "YOUR_HF_USERNAME/roman-urdu-sentiment"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForSequenceClassification.from_pretrained(repo)

enc = tok("maza a gya movie dakh k", truncation=True, max_length=128, return_tensors="pt")
with torch.no_grad():
    probs = torch.softmax(model(**enc).logits, dim=-1)[0]
print(["Negative", "Neutral", "Positive"][int(probs.argmax())], float(probs.max()))
```

## Training

- Data: [Aimlab/Sentiment-Analysis-Roman-Urdu](https://huggingface.co/datasets/Aimlab/Sentiment-Analysis-Roman-Urdu), 17,898 rows after dropping one blank label. See the dataset page for its license.
- Split: 80/20, stratified, `random_state=42`.
- Max length 128, 3 epochs, batch size 16, learning rate 2e-5, Hugging Face `Trainer`, Kaggle T4 GPU.

## Limitations

About 1 in 5 predictions is wrong, and negative comments are missed most often. Roman Urdu spelling varies widely, and short or sarcastic text is hard. Labels in the dataset are noisy. Not suitable for high-stakes decisions.
