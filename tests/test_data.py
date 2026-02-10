"""
Tests for the offline token-file loader (output of scripts/prepare_data.py).

    pytest tests/test_data.py -v
"""
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from configs.train_config import TrainConfig, parse_args_into_config
from src.training.data import TokenFileDataset, create_dataloaders


def _write_tokens(path: Path, n: int) -> None:
    np.arange(n, dtype=np.uint16).tofile(path)


def test_val_windows_are_consecutive(tmp_path):
    _write_tokens(tmp_path / "val.bin", 100)
    ds = TokenFileDataset(tmp_path / "val.bin", max_seq_len=16, random_windows=False)
    windows = [w["input_ids"] for w in ds]
    assert len(windows) == 6
    assert torch.equal(torch.cat(windows), torch.arange(96))


def test_train_windows_are_contiguous_and_seeded(tmp_path):
    _write_tokens(tmp_path / "train.bin", 10_000)

    def starts(seed):
        it = iter(TokenFileDataset(tmp_path / "train.bin", 16, random_windows=True, seed=seed))
        return [next(it)["input_ids"][0].item() for _ in range(5)]

    assert starts(1) == starts(1)
    assert starts(1) != starts(2)

    w = next(iter(TokenFileDataset(tmp_path / "train.bin", 16, random_windows=True)))["input_ids"]
    assert torch.equal(w, torch.arange(w[0].item(), w[0].item() + 16))
    assert torch.equal(
        next(iter(TokenFileDataset(tmp_path / "train.bin", 16, True)))["labels"], w
    )


def test_dataloader_workers_get_different_streams(tmp_path):
    _write_tokens(tmp_path / "train.bin", 10_000)
    ds = TokenFileDataset(tmp_path / "train.bin", 16, random_windows=True)
    # batch_size=1 alternates workers: item 0 from worker 0, item 1 from worker 1.
    it = iter(DataLoader(ds, batch_size=1, num_workers=2))
    first, second = next(it)["input_ids"], next(it)["input_ids"]
    assert not torch.equal(first, second)


def test_create_dataloaders_uses_local_token_dir(tmp_path):
    _write_tokens(tmp_path / "train.bin", 10_000)
    _write_tokens(tmp_path / "val.bin", 1_000)
    config = TrainConfig(output_dir=str(tmp_path / "ckpt"), log_dir=str(tmp_path / "logs"))
    config.data.dataset_name = str(tmp_path)
    config.data.max_seq_len = 16
    config.data.num_workers = 0
    config.micro_batch_size = 4

    train_loader, val_loader = create_dataloaders(config)
    assert next(iter(train_loader))["input_ids"].shape == (4, 16)
    assert torch.equal(next(iter(val_loader))["input_ids"], torch.arange(64).view(4, 16))


def test_cli_total_tokens_sets_max_steps(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # TrainConfig() creates checkpoints/ and logs/ in cwd
    argv = ["train.py", "--total_tokens", "3584", "--micro_batch_size", "2",
            "--gradient_accumulation_steps", "2", "--max_seq_len", "64"]
    monkeypatch.setattr(sys, "argv", argv)
    assert parse_args_into_config().max_steps == 14
    monkeypatch.setattr(sys, "argv", argv + ["--max_steps", "5"])
    assert parse_args_into_config().max_steps == 5
