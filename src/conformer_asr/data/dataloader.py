from __future__ import annotations

import math
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Sampler


# ---- batch

class Batch(dict):

    ALIASES = {"targets": "tokens", "target_lengths": "token_lengths"}

    def _key(self, key):
        return self.ALIASES.get(key, key) if not dict.__contains__(self, key) else key

    def __getitem__(self, key):
        return dict.__getitem__(self, self._key(key))

    def __contains__(self, key) -> bool:
        return dict.__contains__(self, self._key(key))

    def get(self, key, default=None):
        return dict.get(self, self._key(key), default)

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name) from None

    def to(self, device, non_blocking: bool = False) -> "Batch":
        #move tensors to GPU
        return Batch({k: v.to(device, non_blocking=non_blocking) if torch.is_tensor(v) else v
                      for k, v in self.items()})

    @property
    def batch_size(self) -> int:
        return len(self["feature_lengths"])


def collate_fn(samples: Sequence[dict], *, pad_id: int = 0, feature_pad_value: float = 0.0) -> Batch:
    #pad dataset examples
    features = [s["features"] for s in samples]    # B x [T_b, 80]
    tokens = [s["tokens"].long() for s in samples]    # B x [U_b]
    return Batch({
        "features": pad_sequence(features, batch_first=True, padding_value=feature_pad_value),  # [B, T_max, 80]
        "feature_lengths": torch.tensor([f.shape[0] for f in features], dtype=torch.long),    # [B]
        "tokens": pad_sequence(tokens, batch_first=True, padding_value=pad_id),    # [B, U_max]
        "token_lengths": torch.tensor([t.shape[0] for t in tokens], dtype=torch.long),    # [B]
        "transcripts": [s["transcript"] for s in samples],
        "utterance_ids": [s["utterance_id"] for s in samples],
    })



class Collate:

    def __init__(self, pad_id: int = 0, feature_pad_value: float = 0.0):
        self.pad_id, self.feature_pad_value = pad_id, feature_pad_value

    def __call__(self, samples: Sequence[dict]) -> Batch:
        return collate_fn(samples, pad_id=self.pad_id, feature_pad_value=self.feature_pad_value)


# ------sampler
def encoder_frames(num_frames):
    return ((np.asarray(num_frames) - 1) // 2-1) // 2

class LengthBucketBatchSampler(Sampler[list[int]]):
    #yields lists of indices s.t. utterances have similar length
    #per epoch-- shuffle all indices
    # sort each pool by length and cut into batches
    #then shuffle the order of all batches 
    def __init__(self, lengths: Sequence[int], *, batch_size: int | None = None, max_frames: int | None = None, 
            token_lengths: Sequence[int] | None = None, max_cells: int | None = None, shuffle: bool = True, 
            bucket_size_multiplier: int = 100, drop_last: bool = False, seed: int = 0):
        dynamic = max_frames is not None or max_cells is not None
        if (batch_size is None) == (not dynamic):
            raise ValueError("give either batch_size or one of either max_frames/max_cells")
        if max_cells is not None and token_lengths is None:
            raise ValueError("max_cells needs token_lengths")

        self.lengths = np.asarray(lengths, dtype=np.int64)
        self.enc = encoder_frames(self.lengths)
        self.tokens = None if token_lengths is None else np.asarray(token_lengths, dtype=np.int64)
        if max_frames is not None and self.lengths.max() > max_frames:
            raise ValueError(f"an utterance has {self.lengths.max()} frames > max_frames={max_frames}")
        if max_cells is not None and (self.enc * (self.tokens + 1)).max() > max_cells:
            raise ValueError(f"an utterance has {(self.enc * (self.tokens + 1)).max()} lattice cells > max_cells={max_cells}")
        self.batch_size, self.max_frames, self.max_cells = batch_size, max_frames, max_cells
        self.batch_size, self.max_frames, self.max_cells = batch_size, max_frames, max_cells
        self.shuffle, self.drop_last, self.seed = shuffle, drop_last, seed
        if batch_size is not None:
            per_batch = batch_size
        else:
            med_t, cands = int(np.median(self.lengths)), []
            if max_frames is not None:
                cands.append(max_frames // med_t)
            if max_cells is not None:
                cands.append(max_cells // int(np.median(self.enc * (self.tokens + 1))))
            per_batch = max(1, min(cands))
        self.pool = per_batch * bucket_size_multiplier
        self.epoch, self.start_batch = 0, 0
        self._cache: tuple[int, list[list[int]]] | None = None

    def set_epoch(self, epoch: int, start_batch: int = 0) -> None:
        #start_batch > 0 -> resume mid-epoch
        self.epoch, self.start_batch = epoch, start_batch
    
    def _over(self, n:int, t_max: int, u_max: int) -> bool:
        if self.max_frames is not None and n * t_max > self.max_frames:
            return True
        return self.max_cells is not None and n * int(encoder_frames(t_max)) * (u_max + 1) > self.max_cells

    def _cut(self, order: np.ndarray) -> list[list[int]]:
        if self.batch_size is not None:
            batches = [order[i:i + self.batch_size].tolist() for i in range(0, len(order), self.batch_size)]
            if self.drop_last and batches and len(batches[-1]) < self.batch_size:
                batches.pop()
            return batches
        batches, cur, t_max, u_max = [], [], 0, 0
        for i in order.tolist():
            t, u = int(self.lengths[i]), 0 if self.tokens is None else int(self.tokens[i])
            if cur and self._over(len(cur) +1, max(t_max, t), max(u_max, u)):
                batches.append(cur)
                cur, t_max, u_max = [], 0, 0
            cur.append(i)
            t_max, u_max = max(t_max, t), max(u_max, u)
        if cur:
            batches.append(cur)
        return batches

    def batches(self, epoch: int) -> list[list[int]]:
        if self._cache and self._cache[0] == epoch:
            return self._cache[1]
        if not self.shuffle:
            order = np.argsort(self.lengths, kind="stable")
            out = self._cut(order)
        else:
            rng = np.random.default_rng((self.seed, epoch))
            perm = rng.permutation(len(self.lengths))
            out = []
            for start in range(0, len(perm), self.pool):
                pool = perm[start:start + self.pool]
                out += self._cut(pool[np.argsort(self.lengths[pool], kind="stable")])
            out = [out[i] for i in rng.permutation(len(out))]
        self._cache = (epoch, out)
        return out

    def __iter__(self) -> Iterator[list[int]]:
        epoch, start = self.epoch, self.start_batch
        self.epoch, self.start_batch = epoch + 1, 0
        yield from self.batches(epoch)[start:]

    def __len__(self) -> int:
        return len(self.batches(self.epoch)) - self.start_batch


# ------ factory
def create_dataloader(splits: Sequence[str], *, data_cfg: dict, train: bool, repo_root: str | Path = ".",
                      tokenizer=None, feature_extractor=None, batch_size: int | None = None,
                      max_frames_per_batch: int | None = None, max_cells_per_batch: int | None = None, num_workers: int | None = None,
                      seed: int = 0, pin_memory: bool | None = None) -> DataLoader:
    #dataLoader for splits
    #train=True: SpecAugment on, max_duration_s filter on, length-bucketed batches reshuffled every epoch
    # train=False (dev/test): no augmentation, nothing dropped, deterministic order sorted by length
    #Example (for student 3)
    #    train_loader = create_dataloader(cfg["pilot_train_splits"], data_cfg=cfg, train=True, seed=2)
    #    dev_loader = create_dataloader(["dev-clean"], data_cfg=cfg, train=False)
    #    for batch in train_loader:
    #        batch = batch.to(device, non_blocking=True)
    #        logits, enc_len = model(batch.features, batch.feature_lengths, batch.tokens, batch.token_lengths)
    from .dataset import LibriSpeechDataset

    dl = data_cfg.get("dataloader", {})
    dataset = LibriSpeechDataset.from_config(data_cfg, splits, train=train, repo_root=repo_root,
                                             tokenizer=tokenizer, feature_extractor=feature_extractor)
    if batch_size is None and max_frames_per_batch is None and max_cells_per_batch is None:
        max_frames_per_batch = dl.get("max_frames_per_batch")
        max_cells_per_batch = dl.get("max_cells_per_batch")
    dynamic = max_frames_per_batch is not None or max_cells_per_batch is not None
    if not dynamic:
        batch_size = batch_size or dl.get("batch_size", 16)
    bucket = dl.get("bucket_by_length", True)
    
    
    
    sampler = LengthBucketBatchSampler(
        dataset.num_frames, batch_size=None if dynamic else batch_size, max_frames=max_frames_per_batch, 
        token_lengths=dataset.num_tokens, max_cells=max_cells_per_batch, shuffle=train,
        bucket_size_multiplier=dl.get("bucket_size_multiplier", 100) if bucket else 1,
        drop_last=train and dl.get("drop_last", False), seed=seed)
    num_workers = dl.get("num_workers", 4) if num_workers is None else num_workers
    pin = (dl.get("pin_memory", True) and torch.cuda.is_available()) if pin_memory is None else pin_memory
    return DataLoader(dataset, batch_sampler=sampler,
                      collate_fn=Collate(pad_id=dataset.tokenizer.pad_id),
                      num_workers=num_workers, pin_memory=pin,
                      persistent_workers=num_workers > 0,
                      generator=torch.Generator().manual_seed(seed))
