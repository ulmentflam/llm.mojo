#!/usr/bin/env python3
"""
Downloads and tokenizes the HellaSwag validation split for multiple-choice
completion-style evaluation.
- HellaSwag: https://github.com/rowanz/hellaswag (blocked; fetched from the
  Hugging Face mirror https://huggingface.co/datasets/Rowan/hellaswag)
- The tokenization is the GPT-2 tokenizer via tiktoken.

Each example is a context plus 4 candidate endings; the correct ending is
whichever completion the model assigns the lowest average per-token loss.
GPT-2 124M scores roughly 29-30% completion-style accuracy on this split
(see Karpathy's llm.c reference implementation, dev/data/hellaswag.py).

The output is written to a newly created .hellaswag/ folder as
hellaswag_val.bin, in the eval-file format (data/utils.py's write_evalfile) —
a 256-int32 header followed by one uint16 stream per example (see
write_evalfile's docstring for the exact layout). Read by llmm's
EvalDataLoader for evaluation in Mojo.
"""

import os
import json
import argparse

from utils import get_gpt2_encoding, write_evalfile

DATA_CACHE_DIR = os.path.join(os.path.dirname(__file__), ".hellaswag")

# The original rowanz/hellaswag GitHub repo is access-blocked (raw URLs answer
# 404), so we pull the official parquet mirror from the Hugging Face Hub and
# convert it to the jsonl schema the original repo used.
HF_REPO = "Rowan/hellaswag"
HELLASWAGS = {
    "train": "data/train-00000-of-00001.parquet",
    "val": "data/validation-00000-of-00001.parquet",
    "test": "data/test-00000-of-00001.parquet",
}


def rows_to_jsonl(rows: "list[dict]", out_path: str) -> int:
    """Write HellaSwag rows (parquet schema) as jsonl; return the row count.

    The parquet stores ``label`` as a string ("0".."3"); the original jsonl
    (and render_example) use an int. The test split has no labels (empty
    string), which becomes -1. Written to a temp file and renamed.
    """
    tmp_path = out_path + ".part"
    n = 0
    try:
        with open(tmp_path, "w") as f:
            for row in rows:
                label = row["label"]
                label = int(label) if str(label).strip() != "" else -1
                example = {
                    "ind": int(row["ind"]),
                    "activity_label": row["activity_label"],
                    "ctx_a": row["ctx_a"],
                    "ctx_b": row["ctx_b"],
                    "ctx": row["ctx"],
                    "split": row["split"],
                    "split_type": row["split_type"],
                    "label": label,
                    "endings": list(row["endings"]),
                    "source_id": row["source_id"],
                }
                f.write(json.dumps(example) + "\n")
                n += 1
        if n == 0:
            raise RuntimeError(f"no rows to write to {out_path}")
        os.replace(tmp_path, out_path)
    except BaseException:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise
    return n


def download(split: str) -> None:
    """Fetch the HellaSwag split from the HF mirror into DATA_CACHE_DIR as jsonl."""
    os.makedirs(DATA_CACHE_DIR, exist_ok=True)
    data_filename = os.path.join(DATA_CACHE_DIR, f"hellaswag_{split}.jsonl")
    if os.path.exists(data_filename):
        print(f"{data_filename} already exists, skipping download...")
        return
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq

    print(f"Downloading {HF_REPO}/{HELLASWAGS[split]} to {data_filename}...")
    parquet_path = hf_hub_download(
        repo_id=HF_REPO, repo_type="dataset", filename=HELLASWAGS[split]
    )
    rows = pq.read_table(parquet_path).to_pylist()
    n = rows_to_jsonl(rows, data_filename)
    print(f"Wrote {n} examples to {data_filename}")


def render_example(example: dict) -> dict:
    """Tokenize one HellaSwag example into write_evalfile's expected shape.

    Each of the 4 endings is tokenized with a leading space prepended (GPT-2's
    BPE treats " word" and "word" as different tokens, and the context never
    ends with a trailing space, so this matches how the model would actually
    see a continuation).
    """
    enc = get_gpt2_encoding()
    ctx_tokens = enc.encode(example["ctx"])
    ending_tokens = [enc.encode(" " + ending) for ending in example["endings"]]
    return {
        "label": example["label"],
        "ctx_tokens": ctx_tokens,
        "ending_tokens": ending_tokens,
    }


def tokenize(split: str = "val") -> None:
    download(split)
    jsonl_path = os.path.join(DATA_CACHE_DIR, f"hellaswag_{split}.jsonl")
    datas = []
    with open(jsonl_path, "r") as f:
        for line in f:
            example = json.loads(line)
            datas.append(render_example(example))
    filename = os.path.join(DATA_CACHE_DIR, f"hellaswag_{split}.bin")
    write_evalfile(filename, datas)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="HellaSwag dataset preprocessing")
    parser.add_argument(
        "-s",
        "--split",
        type=str,
        default="val",
        choices=["train", "val", "test"],
        help="HellaSwag split, train|val|test",
    )
    args = parser.parse_args()
    tokenize(args.split)
