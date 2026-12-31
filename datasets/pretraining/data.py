# This script used to pull training data and prepare it
# to be used in pretraining stage. Using the Modal
# server as the sharding compute and storage platform.

# To be imported:
# [X] climbix-400b-shuffle
# [X] cosmopedia-v2
# [X] tinystories-gpt4-clean

import modal

image = modal.Image.debian_slim(python_version="3.12").pip_install("datasets")

app = modal.App("setup-pretraining-data")
vol = modal.Volume.from_name("ousia", create_if_missing=False)

# List of datasets (repo_id, subset, target_tokens)
# Exact totals (Main + Annealing + val_holdout + qad_replay) 
# from README.md overshot for cleaning/filtering margin.
DATASETS = [
    ("karpathy/climbmix-400b-shuffle", None, 14_560_000_000),  # 13.864B + ~5%
    ("HuggingFaceTB/smollm-corpus", "cosmopedia-v2", 6_095_000_000),  # 5.803B + ~5%
    ("karpathy/tinystories-gpt4-clean", None, 480_000_000),  # 0.453B + ~5%
]


@app.function(
    image=image,
    volumes={"/data": vol},
    secrets=[modal.Secret.from_name("huggingface")],
    timeout=28800,  # Override 5 min default to 8 hour
)
def download_datasets():
    import json
    import datasets as ds
    import gc

    for repo_id, subset, target_tokens in DATASETS:
        name = repo_id.replace("/", "_")

        down = ds.load_dataset(repo_id, name=subset, split="train", streaming=True)
        down_path = f"/data/datasets/pretraining/{name}.jsonl"

        # Training data are not in tokens and instead
        # in characters so we need to estimate how much
        # we have downloaded in tokens via multiplying
        # by 4 which ~equal to 1 token.
        est_chars = target_tokens * 4
        seen_chars = 0
        next_percent = 1

        with open(down_path, "w", encoding="utf-8") as f:
            # Loop until seen_chars are equal or more
            # than required chars (target tokens in chars)
            for row in down:
                text = row["text"]
                if not text:
                    continue
                f.write(json.dumps({"text": text}) + "\n")
                seen_chars += len(text)

                # Percentage reports
                percent = (seen_chars/est_chars) * 100
                if percent >= next_percent:
                    print(f"[{name}] {min(int(percent), 100)}%", flush=True)
                    next_percent = int(percent) + 1

                # Finish when tokens met
                if seen_chars >= est_chars:
                    break

        # Garbage collection
        del down
        gc.collect()

        # Persist each dataset as it finishes
        vol.commit()


@app.local_entrypoint()
def main():
    download_datasets.remote()
