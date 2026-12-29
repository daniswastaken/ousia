# This script used to pull training data and prepare it
# to be used in pretraining stage. Using the Modal
# server as the sharding compute and storage platform.

# To be imported:
# [X] climbix-400b-shuffle
# [ ] cosmopedia-v2
# [ ] Nemotron-CC-Math-v1 (discarding LaTeX is required)
# [ ] Nemotron-CC-Code-v1 (only pickup short Python)
# [ ] tinystories-gpt4-clean

# Synthetic inline (TBD) [Arithmetic + short Python]

import os
import modal

image = modal.Image.debian_slim(python_version="3.12").pip_install("datasets")

app = modal.App("setup-pretraining-data")
vol = modal.Volume.from_name("ousia", create_if_missing=False)

# List of datasets (repo_id, target_tokens)
DATASETS = [
    ("karpathy/climbmix-400b-shuffle", 100),  # quick test 100 tokens
]


@app.function(
    image=image, volumes={"/data": vol}, 
    secrets=[modal.Secret.from_name("huggingface")],
    timeout=28800 # Override 5 mint default to 8 hour
)
def download_datasets():
    import json
    import datasets as ds

    for repo_id, target_tokens in DATASETS:
        name = repo_id.replace("/", "_")

        down = ds.load_dataset(repo_id, split="train", streaming=True)
        down_path = f"/data/datasets/pretraining/{name}.jsonl"

        # Training data are not in tokens and instead
        # in characters so we need to estimate how much
        # we have downloaded in tokens via multiplying
        # by 4 which ~equal to 1 token.
        est_chars = target_tokens * 4
        seen_chars = 0

        with open(down_path, "w", encoding="utf-8") as f:
            # Loop until seen_chars are equal or more
            # than required chars (target tokens in chars)
            for row in down:
                text = row["text"]
                if not text:
                    continue
                f.write(json.dumps({"text": text}) + "\n")
                seen_chars += len(text)
                if seen_chars >= est_chars:
                    break

    # Make the changes to the server disk
    vol.commit()


@app.local_entrypoint()
def main():
    download_datasets.remote()
