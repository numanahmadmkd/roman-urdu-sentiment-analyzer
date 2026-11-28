FROM python:3.11-slim

WORKDIR /app

# CPU-only PyTorch keeps the image small
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir fastapi uvicorn transformers

COPY main.py .
COPY frontend ./frontend

# The model is downloaded from Hugging Face Hub on startup
ENV HF_MODEL_REPO=numanmkd4/roman-urdu-sentiment
ENV HF_HOME=/tmp/hf

EXPOSE 7860
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "7860"]
