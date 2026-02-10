"""
Tokenize the training corpus into flat uint16 token files for offline training.

Run once on a machine with internet, upload the output directory as a Kaggle
dataset, and train with --dataset_name pointing at it:

    python scripts/prepare_data.py --out ../adamoe_tokens

Writes val.bin and train.bin (uint16 token ids, one flat stream with EOS between
documents) plus meta.json recording which dataset/tokenizer produced them.
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from configs.train_config import DataConfig

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

log = logging.getLogger("prepare_data")

# AdaMoEConfig.vocab_size. PackedTextDataset silently maps larger ids to 0.
MODEL_VOCAB = 32_000
# Tokens per chunk pulled from PackedTextDataset. The output is one flat stream,
# so chunk boundaries don't matter; this only sets write granularity.
CHUNK = 65_536
LOG_EVERY = 25_000_000


def write_split(split: str, out_path: Path, n_tokens: int, cfg: "DataConfig") -> int:
    """Stream `split`, tokenize, and write the first `n_tokens` tokens to `out_path`."""
    from src.training.data import PackedTextDataset

    ds = PackedTextDataset(
        dataset_name=cfg.dataset_name,
        tokenizer_name=cfg.tokenizer_name,
        max_seq_len=CHUNK,
        split=split,
        streaming=True,
        shuffle_buffer_size=cfg.shuffle_buffer_size,
        seed=cfg.seed,
    )
    vocab = len(ds.tokenizer)
    if vocab > MODEL_VOCAB:
        raise SystemExit(
            f"{cfg.tokenizer_name} has {vocab} ids; ids >= {MODEL_VOCAB} would be "
            f"clamped to 0. Use a tokenizer with <= {MODEL_VOCAB} ids."
        )

    written, t0 = 0, time.time()
    with open(out_path, "wb") as f:
        for item in ds:
            ids = item["input_ids"][: n_tokens - written].numpy().astype(np.uint16)
            f.write(ids.tobytes())
            if (written + len(ids)) // LOG_EVERY > written // LOG_EVERY:
                rate = (written + len(ids)) / (time.time() - t0)
                log.info("%s: %.0fM / %.0fM tokens (%.0fK tok/s)",
                         split, (written + len(ids)) / 1e6, n_tokens / 1e6, rate / 1e3)
            written += len(ids)
            if written >= n_tokens:
                break

    if written < n_tokens:
        log.warning("%s split ran out after %d tokens (asked for %d)", split, written, n_tokens)
    log.info("wrote %s: %d tokens in %.0fs", out_path, written, time.time() - t0)
    return written


def main() -> None:
    from configs.train_config import DataConfig

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cfg = DataConfig()

    parser = argparse.ArgumentParser(description="Tokenize corpus into uint16 token files.")
    parser.add_argument("--out", type=Path, required=True, help="Output directory")
    parser.add_argument("--train_tokens", type=int, default=1_000_000_000)
    parser.add_argument("--val_tokens", type=int, default=5_000_000)
    parser.add_argument("--dataset_name", default=cfg.dataset_name)
    parser.add_argument("--tokenizer_name", default=cfg.tokenizer_name)
    args = parser.parse_args()

    cfg.dataset_name, cfg.tokenizer_name = args.dataset_name, args.tokenizer_name
    args.out.mkdir(parents=True, exist_ok=True)

    # Validation first: it is small, so a broken dataset/tokenizer fails fast.
    counts = {
        "val.bin": write_split("validation", args.out / "val.bin", args.val_tokens, cfg),
        "train.bin": write_split("train", args.out / "train.bin", args.train_tokens, cfg),
    }
    meta = {
        "dataset_name": cfg.dataset_name,
        "tokenizer_name": cfg.tokenizer_name,
        "dtype": "uint16",
        "tokens": counts,
    }
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2))
    log.info("done: %s", meta)


if __name__ == "__main__":
    main()
