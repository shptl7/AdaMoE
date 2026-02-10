"""
AdaMoE Data Pipeline
=====================
Streaming data loader for SlimPajama (or any HuggingFace text dataset).

Key design:
  1. STREAMING — never downloads the full 627B-token dataset
  2. PACKING  — concatenates documents and chunks into fixed-length sequences
     (no padding waste, no truncation loss)
  3. SHUFFLING — maintains a shuffle buffer for randomness despite streaming

The packing strategy:
    doc1_tokens + [EOS] + doc2_tokens + [EOS] + doc3_tokens + ...
    → split into chunks of exactly `max_seq_len` tokens
    → no padding needed, every token contributes to training

Usage:
    from src.training.data import create_dataloaders
    train_loader, val_loader = create_dataloaders(config)
    for batch in train_loader:
        input_ids = batch["input_ids"]  # (batch_size, max_seq_len)
        labels = batch["labels"]        # same, shifted internally by model
"""

from pathlib import Path

import torch
from torch.utils.data import IterableDataset, DataLoader
from typing import Iterator, Optional
import numpy as np


class PackedTextDataset(IterableDataset):
    """
    Streaming dataset that packs tokenized documents into fixed-length chunks.
    
    How it works:
    1. Stream documents from HuggingFace datasets (no full download)
    2. Tokenize each document
    3. Concatenate all tokens with EOS separators into a long buffer
    4. Yield chunks of exactly `max_seq_len` tokens
    
    Why packing matters:
    - Without packing: short docs get padded → ~30% tokens are wasted padding
    - With packing: 100% of tokens are real data → faster training
    - Standard practice in LLM pretraining (GPT-3, Llama, etc.)
    
    Caveat: Documents bleed into each other within a chunk. The model sees
    doc boundaries only via EOS tokens. This is fine for pretraining —
    the causal mask prevents backward information flow anyway.
    """
    
    def __init__(
        self,
        dataset_name: str,
        tokenizer_name: str,
        max_seq_len: int,
        split: str = "train",
        streaming: bool = True,
        shuffle_buffer_size: int = 10_000,
        seed: int = 42,
    ):
        super().__init__()
        self.dataset_name = dataset_name
        self.tokenizer_name = tokenizer_name
        self.max_seq_len = max_seq_len
        self.split = split
        self.streaming = streaming
        self.shuffle_buffer_size = shuffle_buffer_size
        self.seed = seed
        
        # Lazy-load tokenizer (avoid loading in __init__ for pickling)
        self._tokenizer = None
    
    @property
    def tokenizer(self):
        if self._tokenizer is None:
            from transformers import AutoTokenizer
            self._tokenizer = AutoTokenizer.from_pretrained(
                self.tokenizer_name,
                trust_remote_code=True,
            )
            # Ensure we have an EOS token
            if self._tokenizer.eos_token_id is None:
                self._tokenizer.eos_token_id = self._tokenizer.pad_token_id or 0
        return self._tokenizer
    
    def _load_dataset(self):
        """Load the streaming dataset."""
        from datasets import load_dataset
        
        ds = load_dataset(
            self.dataset_name,
            split=self.split,
            streaming=self.streaming,
        )
        
        if self.streaming and self.split == "train":
            ds = ds.shuffle(
                seed=self.seed,
                buffer_size=self.shuffle_buffer_size,
            )
        
        return ds
    
    def _tokenize_and_pack(self, dataset_iter) -> Iterator[dict]:
        """
        Core packing logic:
        
        1. Tokenize documents one at a time
        2. Append tokens + EOS to a running buffer
        3. Whenever buffer >= max_seq_len, yield a chunk and trim buffer
        
        This is memory-efficient: we only hold one chunk + remainder in memory.
        """
        buffer = []
        eos_id = self.tokenizer.eos_token_id
        
        for example in dataset_iter:
            # Get text (SlimPajama uses "text" field)
            text = example.get("text", "")
            if not text or len(text.strip()) < 10:
                continue  # skip empty/tiny documents
            
            # Tokenize (no special tokens — we add EOS manually)
            token_ids = self.tokenizer.encode(
                text,
                add_special_tokens=False,
                truncation=False,
            )
            
            # Map tokens >= 32000 to UNK (0) as per config
            # Also ensure eos_id is within vocab
            safe_eos_id = eos_id if eos_id < 32000 else 0
            safe_token_ids = [t if t < 32000 else 0 for t in token_ids]
            
            # Append tokens + EOS separator
            buffer.extend(safe_token_ids)
            buffer.append(safe_eos_id)
            
            # Yield complete chunks
            while len(buffer) >= self.max_seq_len:
                chunk = buffer[:self.max_seq_len]
                buffer = buffer[self.max_seq_len:]
                
                input_ids = torch.tensor(chunk, dtype=torch.long)
                yield {
                    "input_ids": input_ids,
                    "labels": input_ids.clone(),  # for LM, labels = input_ids
                }
    
    def __iter__(self) -> Iterator[dict]:
        """
        Yield packed chunks of tokenized text.
        
        Handles multi-worker DataLoader by splitting the stream
        across workers (each worker processes different documents).
        """
        dataset = self._load_dataset()
        
        # Handle multi-worker data loading
        worker_info = torch.utils.data.get_worker_info()
        if worker_info is not None:
            # Split stream across workers using skip
            # Worker i processes every N-th document (N = num_workers)
            worker_id = worker_info.id
            num_workers = worker_info.num_workers
            
            # Use different seed per worker for shuffling
            dataset = dataset.shuffle(
                seed=self.seed + worker_id,
                buffer_size=self.shuffle_buffer_size,
            )
            
            # Skip documents: worker 0 gets docs 0,N,2N,...; worker 1 gets 1,N+1,2N+1,...
            filtered = (
                ex for i, ex in enumerate(dataset)
                if i % num_workers == worker_id
            )
            yield from self._tokenize_and_pack(filtered)
        else:
            yield from self._tokenize_and_pack(iter(dataset))


class ValidationDataset(IterableDataset):
    """
    Validation dataset: same packing, but deterministic (no shuffling).
    We take a fixed slice of the validation split.
    """
    
    def __init__(
        self,
        dataset_name: str,
        tokenizer_name: str,
        max_seq_len: int,
        max_examples: int = 5000,
        seed: int = 42,
    ):
        super().__init__()
        self.inner = PackedTextDataset(
            dataset_name=dataset_name,
            tokenizer_name=tokenizer_name,
            max_seq_len=max_seq_len,
            split="validation",
            streaming=True,
            shuffle_buffer_size=1,  # no shuffling for validation
            seed=seed,
        )
        self.max_examples = max_examples
    
    def __iter__(self):
        for i, item in enumerate(self.inner):
            if i >= self.max_examples:
                break
            yield item


class TokenFileDataset(IterableDataset):
    """
    Pre-tokenized flat uint16 token file written by scripts/prepare_data.py.
    Used when --dataset_name points at a local directory (offline training).

    random_windows=True  (train): endless windows at random offsets. Each
        DataLoader worker gets its own RNG stream, otherwise all workers would
        yield identical batches.
    random_windows=False (val): consecutive non-overlapping windows from the
        start of the file, so every evaluation sees the same tokens. Callers
        stop after their own batch limit.
    """

    def __init__(self, path: Path, max_seq_len: int, random_windows: bool, seed: int = 42):
        super().__init__()
        self.path = str(path)
        self.max_seq_len = max_seq_len
        self.random_windows = random_windows
        self.seed = seed

    def _window(self, data: np.ndarray, start: int) -> dict:
        input_ids = torch.from_numpy(data[start:start + self.max_seq_len].astype(np.int64))
        return {"input_ids": input_ids, "labels": input_ids.clone()}

    def __iter__(self) -> Iterator[dict]:
        # Opened here, not in __init__, so the dataset pickles cheaply into workers.
        data = np.memmap(self.path, dtype=np.uint16, mode="r")
        last_start = len(data) - self.max_seq_len
        if not self.random_windows:
            for start in range(0, last_start + 1, self.max_seq_len):
                yield self._window(data, start)
            return

        # Known limitation: --resume replays the same window sequence as the run's
        # start; pass a new --seed on resume if multi-session runs ever matter.
        worker_info = torch.utils.data.get_worker_info()
        worker_id = worker_info.id if worker_info is not None else 0
        rng = np.random.default_rng([self.seed, worker_id])
        while True:
            yield self._window(data, int(rng.integers(0, last_start + 1)))


def _token_dir(config) -> Path | None:
    """Local directory with train.bin / val.bin, or None for a HuggingFace dataset name."""
    path = Path(config.data.dataset_name)
    return path if (path / "train.bin").is_file() else None


def _make_val_dataset(config) -> IterableDataset:
    token_dir = _token_dir(config)
    if token_dir is not None:
        return TokenFileDataset(token_dir / "val.bin", config.data.max_seq_len, random_windows=False)
    return ValidationDataset(
        dataset_name=config.data.dataset_name,
        tokenizer_name=config.data.tokenizer_name,
        max_seq_len=config.data.max_seq_len,
        max_examples=config.eval_steps * config.micro_batch_size,
        seed=config.data.seed,
    )


def create_dataloaders(config) -> tuple:
    """
    Create train and validation DataLoaders.
    
    Args:
        config: TrainConfig instance
    
    Returns:
        (train_loader, val_loader)
    
    Usage:
        train_loader, val_loader = create_dataloaders(config)
        for batch in train_loader:
            input_ids = batch["input_ids"].to(device)  # (B, seq_len)
    """
    token_dir = _token_dir(config)
    if token_dir is not None:
        # config.seed (not data.seed) so --seed replicates differ in data order too.
        train_dataset = TokenFileDataset(
            token_dir / "train.bin", config.data.max_seq_len,
            random_windows=True, seed=config.seed,
        )
    else:
        # Training dataset (streaming, shuffled, packed)
        train_dataset = PackedTextDataset(
            dataset_name=config.data.dataset_name,
            tokenizer_name=config.data.tokenizer_name,
            max_seq_len=config.data.max_seq_len,
            split="train",
            streaming=config.data.streaming,
            shuffle_buffer_size=config.data.shuffle_buffer_size,
            seed=config.data.seed,
        )

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.micro_batch_size,
        num_workers=config.data.num_workers,
        pin_memory=True,
        drop_last=True,  # drop incomplete batches
        # Note: no sampler for IterableDataset
    )
    
    # Validation dataset (deterministic; evaluators cap the batch count)
    val_loader = DataLoader(
        _make_val_dataset(config),
        batch_size=config.micro_batch_size,
        num_workers=0,  # Must be 0 to avoid fork+requests SSL deadlock during training
        pin_memory=True,
        drop_last=True,
    )
    
    return train_loader, val_loader


def create_val_dataloader(config) -> DataLoader:
    """Create only the validation DataLoader to avoid recreating train_loader overhead."""
    return DataLoader(
        _make_val_dataset(config),
        batch_size=config.micro_batch_size,
        num_workers=0,  # 0 to prevent fork+socket deadlocks
        pin_memory=True,
        drop_last=True,
    )
# =============================================================================
# Test the data pipeline independently
# =============================================================================

if __name__ == "__main__":
    """
    Quick test: stream a few batches and print stats.
    
    Run: python -m src.training.data
    """
    from configs.train_config import DataConfig
    
    print("=" * 60)
    print("  AdaMoE Data Pipeline Test")
    print("=" * 60)
    
    data_config = DataConfig()
    
    print(f"  Dataset:    {data_config.dataset_name}")
    print(f"  Tokenizer:  {data_config.tokenizer_name}")
    print(f"  Seq length: {data_config.max_seq_len}")
    print(f"  Streaming:  {data_config.streaming}")
    print()
    
    # Create dataset
    dataset = PackedTextDataset(
        dataset_name=data_config.dataset_name,
        tokenizer_name=data_config.tokenizer_name,
        max_seq_len=data_config.max_seq_len,
        split="train",
        streaming=True,
        shuffle_buffer_size=1000,
    )
    
    # Load tokenizer for decoding
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        data_config.tokenizer_name,
        trust_remote_code=True,
    )
    
    # Test: grab a few samples
    print("Streaming first 5 packed chunks...\n")
    for i, sample in enumerate(dataset):
        if i >= 5:
            break
        ids = sample["input_ids"]
        text_preview = tokenizer.decode(ids[:50], skip_special_tokens=False)
        print(f"  Chunk {i}:")
        print(f"    Shape: {ids.shape}")
        print(f"    Token range: [{ids.min().item()}, {ids.max().item()}]")
        print(f"    Preview: {text_preview[:120]}...")
        print()
    
    # Test DataLoader
    print("Testing DataLoader (batch_size=4, 3 batches)...")
    loader = DataLoader(dataset, batch_size=4, num_workers=0)
    for i, batch in enumerate(loader):
        if i >= 3:
            break
        print(f"  Batch {i}: input_ids={batch['input_ids'].shape}, "
              f"labels={batch['labels'].shape}")
    
    print("\n✅ Data pipeline working! Ready for training.")
    print("=" * 60)