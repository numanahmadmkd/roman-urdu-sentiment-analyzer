# Jazbaat: Roman Urdu Sentiment Analyzer

Jazbaat (جذبات, "feelings") is a web app that reads a comment written in **Roman Urdu** and tells you whether it is **Positive**, **Negative** or **Neutral**, with a confidence score.

Pakistanis write on social media in Roman Urdu every day, but almost no tool understands it. A shop, a drama channel or a news page that gets thousands of Roman Urdu comments has no easy way to know if people are happy or angry. Jazbaat fills that gap.

Built as the Week 10 Day 2 project of the **AKTI Peshawar × Huawei HCCDA-AI × NAVTTC** program.

## Results

| Metric | Value |
|---|---|
| **Test accuracy** | **78.27%** |
| Baseline (always predict Neutral) | 38.5% |
| Test set | 3,580 comments (20%, stratified, seed 42) |

| Label | Precision | Recall | F1 |
|---|---|---|---|
| Negative | 0.74 | 0.68 | 0.71 |
| Neutral | 0.85 | 0.89 | 0.87 |
| Positive | 0.74 | 0.75 | 0.74 |

## Links

- **Model:** [numanmkd4/roman-urdu-sentiment](https://huggingface.co/numanmkd4/roman-urdu-sentiment)
- **Dataset:** [Aimlab/Sentiment-Analysis-Roman-Urdu](https://huggingface.co/datasets/Aimlab/Sentiment-Analysis-Roman-Urdu) (17,899 rows, 17,898 after dropping one blank label)
- **Base model:** [distilbert-base-multilingual-cased](https://huggingface.co/distilbert-base-multilingual-cased)

## What the page looks like

A dark, animated single page with the Jazbaat logo at the top. It has:

- **Analyze tab:** a text box with example comments, and a **mood compass** (a triangle whose dot glides toward the feeling the model leans to).
- **Verdict panel:** an emoji, the label, an animated confidence count, probability bars for all three classes, and a "Mixed signals" badge when the model is unsure.
- **Why this result:** every word is highlighted by how much it pushed the verdict.
- **Live mode:** analyzes while you type.
- **Batch tab:** paste or upload up to 200 comments, see a summary bar and filters, and export the results as CSV.
- Recent history, and copy-result.

## Screenshots

### Analyze: result with mood compass
![Analyze a positive comment](screenshots/01-analyze-positive.png)

### Analyze: a negative comment
![Analyze a negative comment](screenshots/02-analyze-negative.png)

### Why this result: word-by-word highlights
![Word-level explanation](screenshots/03-why-this-result.png)

### Batch mode: summary, filters and CSV export
![Batch analysis](screenshots/04-batch.png)

## How it works

```
User → Frontend (HTML/JS) → POST /predict → FastAPI → fine-tuned DistilBERT → JSON → Frontend
```

The FastAPI server loads the model once at startup, and also serves the frontend, so the page and the API run on one server with no CORS problems.

**Request**
```json
POST /predict
{"text": "maza a gya movie dakh k"}
```
**Response**
```json
{"label": "Positive", "score": 0.97, "probs": {"Negative": 0.01, "Neutral": 0.02, "Positive": 0.97}}
```
(Numbers shown are illustrative.)

## Training

| Setting | Value |
|---|---|
| Model | distilbert-base-multilingual-cased, 3 labels |
| Labels | neg = 0, neutral = 1, pos = 2 |
| Cleaning | dropped the blank-label row, lowercased labels |
| Split | 80% train (14,318) / 20% test (3,580), stratified, `random_state=42` |
| Tokenization | max length 128, truncation |
| Training | 3 epochs, batch size 16, learning rate 2e-5, Hugging Face `Trainer`, Kaggle T4 GPU |

The full notebook is in [`notebook.ipynb`](notebook.ipynb).

## Run it locally

**Requirements:** Python 3.9+

1. Clone the repo
   ```bash
   git clone https://github.com/numanahmadmkd/roman-urdu-sentiment-analyzer.git
   cd roman-urdu-sentiment-analyzer
   ```
2. Install packages
   ```bash
   pip install -r requirements.txt
   ```
3. The trained model is downloaded automatically from Hugging Face on the first run (about 500 MB). Optionally, download it yourself into a folder named `roman-urdu-sentiment` in the project root.
4. Start the server
   ```bash
   uvicorn main:app --reload
   ```
5. Open **http://127.0.0.1:8000** in your browser (API docs are at `/docs`, health check at `/health`).

> Open the page through the server. Opening `index.html` directly will not work, because the page calls `/predict` on the same server.

### Run with Docker (optional)

```bash
docker build -t jazbaat .
docker run -p 7860:7860 jazbaat
```
Then open http://127.0.0.1:7860. The model is downloaded from Hugging Face on startup.

## Project structure

```
roman-urdu-sentiment-analyzer/
├── main.py              # FastAPI backend (POST /predict + serves the frontend)
├── frontend/
│   └── index.html       # Jazbaat web interface
├── notebook.ipynb       # Kaggle training notebook
├── upload_model.py      # uploads the trained model to Hugging Face Hub
├── Dockerfile           # optional: run the app in a container
├── MODEL_CARD.md        # model card shown on the Hugging Face page
├── screenshots/         # images used in this README
├── requirements.txt
├── .gitignore           # keeps the 500 MB model out of GitHub
├── LICENSE              # MIT
└── README.md
```

The `roman-urdu-sentiment/` model folder is not in the repo. It is hosted on Hugging Face Hub (see Links).

## Limitations

- About 1 in 5 predictions is wrong. Negative comments are missed most often (recall 0.68).
- Roman Urdu has no standard spelling (`nahi`, `nahe`, `nahin`), and short or sarcastic comments are hard for the model.
- The dataset labels are noisy, which limits the achievable accuracy.
- Possible improvements: a larger model such as XLM-RoBERTa, more training data, and spelling normalization.

## License

Code is released under the [MIT License](LICENSE). The model is a fine-tune of an Apache-2.0 base model; see the dataset page for the data license.

## Author

**Numan Ahmad**, BS Computer Science, University of Malakand.
Instructor: Aimal Khan, Arfa Karim Technology Incubator (AKTI Peshawar).
