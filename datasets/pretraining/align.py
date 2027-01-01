# Prepare pretraining data for training:
# filter, align, and merge .jsonl files
# into one training-ready .jsonl dataset.

import modal

app = modal.App("align-pretraining-data")
vol = modal.Volume.from_name("ousia", create_if_missing=False)

# List of datasets to be merged (name, path)
DATASETS = [
    ("climbmix", "/data/datasets/pretraining/karpathy_climbmix-400b-shuffle.jsonl"),
    ("smollm", "/data/datasets/pretraining/HuggingFaceTB_smollm-corpus.jsonl"),
    ("tinystories", "/data/datasets/pretraining/karpathy_tinystories-gpt4-clean.jsonl"),
]

OUT_PATH = "/data/datasets/pretraining/train_shuffled.jsonl"
BUCKET_DIR = "/data/tmp/buckets"


# Stream and merge shuffle different datasets
# into one singular .jsonl file.
@app.function(
    volumes={"/data": vol},
    timeout=28800,  # Override 5 min timeout
)
def shuffleMerge():
    import os
    import random
    from contextlib import ExitStack

    # Loading whole 90GB datasets at once will overload
    # RAM, split them to N amount of pieces:
    N_BUCKETS = 256

    SEED = 15
    rng = random.Random(SEED)

    os.makedirs(BUCKET_DIR, exist_ok=True)

    # Open 256 temporary files as buckets. We use ExitStack
    # so that incase this script crashed mid run, all the
    # data will be saved where they currently are instead
    # of needing to finish whole and flush the buckets.
    with ExitStack() as stack:
        buckets = [
            stack.enter_context(
                open(f"{BUCKET_DIR}/b_{i}.jsonl", "w", encoding="utf-8")
            )
            for i in range(N_BUCKETS)
        ]

        # Scatter them into individual buckets after reading
        # line by line.
        for name, path in DATASETS:
            print(f"Scattering {name}...")
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    buckets_idx = rng.randrange(N_BUCKETS)
                    buckets[buckets_idx].write(line + "\n")

    # Gather, shuffle each bucket, append to final file
    with open(OUT_PATH, "w", encoding="utf-8") as out:
        for i in range(N_BUCKETS):
            b_path = f"{BUCKET_DIR}/b_{i}.jsonl"
            with open(b_path, "r", encoding="utf-8") as b:
                lines = b.readlines()
            rng.shuffle(lines)
            out.writelines(lines)
            os.remove(b_path)
            print(f"Merged bucket {i + 1}/{N_BUCKETS}")

    # Delete temp and write all changes to disk
    os.rmdir(BUCKET_DIR)
    os.rmdir(os.path.dirname(BUCKET_DIR))
    vol.commit()


@app.local_entrypoint()
def main():
    shuffleMerge.remote()
