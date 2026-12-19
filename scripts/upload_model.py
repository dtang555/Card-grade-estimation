"""Upload the trained checkpoint to a Hugging Face model repo, where the Space downloads it.

Usage (from the project root, after `huggingface-cli login`):
    python scripts/upload_model.py <your-hf-username>/card-grader
"""

from pathlib import Path
import sys

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[1]
CKPT = ROOT / "models" / "resnet18_full_weighted.pt"

MODEL_CARD = """---
license: mit
library_name: pytorch
tags: [image-regression, trading-cards]
---

# Card grade estimator (ResNet18, two views)

Predicts a 1-10 condition grade for a Pokemon card from front and back photos.
Two views share one ImageNet-pretrained ResNet18; features are concatenated and
regressed with a small MLP. Trained with class-weighted Smooth L1 loss.

Test split (2,587 cards): MAE 0.673, balanced MAE 1.218, exact 52.0%, within one grade 89.6%.

Code, data preparation and evaluation: https://github.com/dtang555/Card-grade-estimation
Not affiliated with or endorsed by any grading company; outputs are estimates.
"""


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    repo_id = sys.argv[1]
    if not CKPT.exists():
        sys.exit(f"No checkpoint at {CKPT}. Train first: python image_analysis/modeling/train.py 10 weighted")

    api = HfApi()
    api.create_repo(repo_id, repo_type="model", exist_ok=True)
    api.upload_file(path_or_fileobj=str(CKPT), path_in_repo=CKPT.name, repo_id=repo_id)
    api.upload_file(path_or_fileobj=MODEL_CARD.encode(), path_in_repo="README.md", repo_id=repo_id)
    print(f"Uploaded to https://huggingface.co/{repo_id}")


if __name__ == "__main__":
    main()
