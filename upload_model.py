"""Upload the trained model to Hugging Face Hub.

Usage (from the project root):
    py upload_model.py YOUR_USERNAME/roman-urdu-sentiment
You will be asked to paste your Hugging Face token (it stays on your computer).
"""
import sys

from huggingface_hub import HfApi, login

if len(sys.argv) != 2 or "/" not in sys.argv[1]:
    sys.exit("Usage: py upload_model.py YOUR_USERNAME/roman-urdu-sentiment")

repo = sys.argv[1]
login()  # asks for the token in the terminal

api = HfApi()
api.create_repo(repo, exist_ok=True)
api.upload_folder(folder_path="roman-urdu-sentiment", repo_id=repo)

card = open("MODEL_CARD.md", encoding="utf-8").read()
card = card.replace("YOUR_HF_USERNAME/roman-urdu-sentiment", repo)
api.upload_file(path_or_fileobj=card.encode("utf-8"), path_in_repo="README.md", repo_id=repo)

print(f"Done. Open https://huggingface.co/{repo}")
