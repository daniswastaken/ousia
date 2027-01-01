# Used to peek large files on Modal's server.

import modal

app = modal.App("peek")
vol = modal.Volume.from_name("ousia", create_if_missing=False)

@app.function(volumes={"/data": vol})
def peek(path: str, n: int = 5000):
    with open(f"/data/datasets/pretraining/{path}", "r", encoding="utf-8", errors="replace") as f:
        print(f.read(n))

@app.local_entrypoint()
def main(path: str = "karpathy_tinystories-gpt4-clean.jsonl"):
    peek.remote(path)
