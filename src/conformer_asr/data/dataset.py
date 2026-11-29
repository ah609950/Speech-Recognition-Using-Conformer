from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from torch.utils.data import Dataset

from .feature_extractor import FeatureExtractor, SpecAugment
from .tokenizer import Tokenizer

MANIFEST_COLUMNS = ["split", "id", "speaker", "chapter", "path", "text", "sr", "num_samples", "duration"]
_DTYPES = {"id": str, "speaker": str, "chapter": str, "text": str, "path": str}

#single-recording input
MIN_SAMPLES = 400 + 6 * 160

def load_waveform(path: str | Path, sample_rate: int = 16000) -> torch.Tensor:
    #audio file -> mono float32 waveform with shape [N] at sample rate
    #zero-padded to at least MIN_SAMPLES
    wav, sr = sf.read(path, dtype="float32", always_2d=True)   # [N,C]
    wav = torch.from_numpy(wav.mean(axis=1))    # [N]
    if sr != sample_rate:
        import torchaudio
        wav = torchaudio.functional.resample(wav, sr, sample_rate)
    if wav.numel() < MIN_SAMPLES:
        wav = torch.nn.functional.pad(wav, (0, MIN_SAMPLES - wav.numel()))
    return wav


# -------- manifests
def scan_split(raw_root: str | Path, split: str) -> pd.DataFrame:
    #one row per recording of raw_root/LibriSpeech/split
    raw_root = Path(raw_root)
    split_dir = raw_root / "LibriSpeech" / split
    if not split_dir.is_dir():
        raise FileNotFoundError(f"{split_dir} does not exist; must run download")
    rows = []
    for trans in sorted(split_dir.rglob("*.trans.txt")):
        for line in trans.read_text().splitlines():
            uid, text = line.split(" ", 1)
            spk, chap, _ = uid.split("-")
            rows.append((split, uid, spk, chap, (trans.parent / f"{uid}.flac").relative_to(raw_root).as_posix(), text))
    df = pd.DataFrame(rows, columns=MANIFEST_COLUMNS[:6])
    with ThreadPoolExecutor(16) as ex:
        info = list(ex.map(lambda p: sf.info(raw_root / p), df.path))
    df["sr"] = [i.samplerate for i in info]
    df["num_samples"] = [i.frames for i in info]
    df["duration"] = df.num_samples / df.sr
    return df


def load_manifest(split: str, *, raw_root: str | Path, manifest_dir: str | Path,
                  build_if_missing: bool = True) -> pd.DataFrame:
    #read manifest_dir/split.csv and (re)build it if missing or old version
    raw_root, manifest_dir = Path(raw_root), Path(manifest_dir)
    cache = manifest_dir / f"{split}.csv"
    marker = raw_root / "LibriSpeech" / split / ".complete"
    stale = cache.exists() and marker.exists() and cache.stat().st_mtime < marker.stat().st_mtime
    if not cache.exists() or stale:
        if not build_if_missing:
            raise FileNotFoundError(f"{cache} missing or stale")
        manifest_dir.mkdir(parents=True, exist_ok=True)
        scan_split(raw_root, split).to_csv(cache, index=False)
    df = pd.read_csv(cache, dtype=_DTYPES, keep_default_na=False)
    missing = set(MANIFEST_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"{cache} lacks columns {sorted(missing)}")
    return df[MANIFEST_COLUMNS]


# -------- dataset
class _PackedStrings:
    #strings stored as one UTF-8 byte array + offsets

    def __init__(self, strings: Sequence[str]):
        encoded = [s.encode("utf-8") for s in strings]
        self._data = np.frombuffer(b"".join(encoded), dtype=np.uint8)
        self._off = np.concatenate([[0], np.cumsum([len(b) for b in encoded], dtype=np.int64)])

    def __len__(self) -> int:
        return len(self._off) - 1

    def __getitem__(self, i: int) -> str:
        return self._data[self._off[i]:self._off[i + 1]].tobytes().decode("utf-8")


class LibriSpeechDataset(Dataset):
    #Paired LibriSpeech recordings and transcripts for one or more splits.

    #Args:
    #    splits: e.g. ["train-clean-100"] or ["dev-clean"]
    #    raw_root: folder that contains LibriSpeech/ (root in data.yaml)
    #    manifest_dir: per-split manifest CSVs.
    #    tokenizer: frozen :class:Tokenizer.
    #    feature_extractor: :class:FeatureExtractor (log-mel + normalization)
    #    spec_augment: :class:SpecAugment for training, None for dev/test
    #    max_duration_s: drop longer recordings (training only; None keeps all)
    

    def __init__(self, splits: Sequence[str], *, raw_root: str | Path, manifest_dir: str | Path,
                 tokenizer: Tokenizer, feature_extractor: FeatureExtractor,
                 spec_augment: SpecAugment | None = None, max_duration_s: float | None = None):
        self.splits = list(splits)
        self.raw_root = Path(raw_root)
        self.tokenizer = tokenizer
        self.feature_extractor = feature_extractor
        self.spec_augment = spec_augment
        sr = feature_extractor.config.sample_rate

        df = pd.concat([load_manifest(s, raw_root=raw_root, manifest_dir=manifest_dir) for s in self.splits],
                       ignore_index=True)
        if (df.sr != sr).any():
            raise ValueError(f"expected {sr} Hz audio only, found {sorted(df.sr.unique())}")
        self.num_dropped = 0
        if max_duration_s is not None:
            keep = df.duration <= max_duration_s
            self.num_dropped = int((~keep).sum())
            df = df[keep].reset_index(drop=True)
        if df.empty:
            raise ValueError(f"no recordings left in {self.splits}")

        # Tokenize every transcript once and store the IDs as a flat array + offsets
        ids = tokenizer.encode(df.text.tolist())
        lengths = np.fromiter((len(x) for x in ids), dtype=np.int64, count=len(ids))
        if (lengths == 0).any():
            raise ValueError("empty token sequence (empty transcript?)")
        self._tok_flat = np.concatenate([np.asarray(x, dtype=np.int32) for x in ids])
        self._tok_off = np.concatenate([[0], np.cumsum(lengths)])
        if (self._tok_flat == tokenizer.blank_id).any():
            raise ValueError("blank id appears as a target")

        self._ids = _PackedStrings(df.id.tolist())
        self._paths = _PackedStrings(df.path.tolist())
        self._texts = _PackedStrings(df.text.tolist())
        self.num_samples = df.num_samples.to_numpy(np.int64)
        self.num_frames = np.asarray(feature_extractor.num_frames(self.num_samples), dtype=np.int64)
        self.num_tokens = lengths
        self.durations = df.duration.to_numpy(np.float64)

    @classmethod
    def from_config(cls, cfg: dict, splits: Sequence[str], *, train: bool, repo_root: str | Path = ".",
                    tokenizer: Tokenizer | None = None,
                    feature_extractor: FeatureExtractor | None = None) -> "LibriSpeechDataset":
        #build from configs/data.yaml
        repo_root = Path(repo_root)
        if train and set(splits) & set(cfg["dev_splits"] + cfg["test_splits"]):
            raise ValueError(f"refusing to train on evaluation splits {splits}")
        return cls(splits, raw_root=repo_root / cfg["root"], manifest_dir=repo_root / cfg["manifest_dir"],
                   tokenizer=tokenizer or Tokenizer.from_config(cfg, repo_root),
                   feature_extractor=feature_extractor or FeatureExtractor.from_data_config(cfg, repo_root),
                   spec_augment=SpecAugment.from_data_config(cfg) if train else None,
                   max_duration_s=cfg.get("dataloader", {}).get("max_duration_s") if train else None)

    def __len__(self) -> int:
        return len(self._ids)

    def utterance_id(self, index: int) -> str:
        return self._ids[index]

    def transcript(self, index: int) -> str:
        return self._texts[index]

    def tokens(self, index: int) -> np.ndarray:
        return self._tok_flat[self._tok_off[index]:self._tok_off[index + 1]]

    def load_audio(self, index: int) -> torch.Tensor:
        # mono float32 waveform shape [N] in [-1, 1]
        wav, sr = sf.read(self.raw_root / self._paths[index], dtype="float32", always_2d=False)
        if wav.ndim != 1:
            raise ValueError(f"{self._paths[index]} is not mono")
        if sr != self.feature_extractor.config.sample_rate:
            raise ValueError(f"{self._paths[index]}: {sr} Hz")
        return torch.from_numpy(wav)

    def __getitem__(self, index: int) -> dict:
        features = self.feature_extractor(self.load_audio(index))    # [T, 80]
        if self.spec_augment is not None:
            features = self.spec_augment(features)
        return {
            "features": features,
            "tokens": torch.from_numpy(self.tokens(index).astype(np.int64)), # [U]
            "transcript": self._texts[index],
            "utterance_id": self._ids[index],
        }

