# Prepare pretraining data for training:
# filter, align, and merge .jsonl files
# into one training-ready .jsonl dataset.

import modal

app = modal.App("align-pretraining-data")
vol = modal.Volume.from_name("ousia", create_if_missing=False)


