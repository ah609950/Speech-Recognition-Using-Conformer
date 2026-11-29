from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import torch
from torch import Tensor, nn


# ---------config
@dataclass(frozen=True)
class FeatureConfig:
    """Every number that defines the features. ``from_data_config`` reads configs/data.yaml."""

    sample_rate: int = 16000
    num_mel_bins: int = 80
    window_ms: float = 25.0
    hop_ms: float = 10.0
    n_fft: int = 512
    window: str = "hann"
    preemphasis: float = 0.0
    power: float = 2.0
    f_min: float = 20.0
    f_max: float = 8000.0
    mel_scale: str = "htk"
    log_floor: float = 1e-10
    normalization: str = "utterance"    # utterance | global | none
    cmvn_path: str | None = None

    @property
    def win_length(self) -> int:
        #L; samples per analysis window 
        return int(round(self.sample_rate * self.window_ms / 1000))

    @property
    def hop_length(self) -> int:
        #H; samples between frame starts
        return int(round(self.sample_rate * self.hop_ms / 1000))

    @property
    def n_freqs(self) -> int:
        return self.n_fft // 2 + 1

    @classmethod
    def from_data_config(cls, cfg: dict, repo_root: str | Path | None = None) -> "FeatureConfig":
        f = dict(cfg.get("features", {}))
        if f.get("cmvn_path") and repo_root is not None:
            f["cmvn_path"] = str(Path(repo_root) / f["cmvn_path"])
        return cls(sample_rate=cfg["sample_rate"], num_mel_bins=cfg["num_mel_bins"],
                   window_ms=cfg["window_ms"], hop_ms=cfg["hop_ms"], **f)

    def validate(self) -> None:
        if self.n_fft < self.win_length:
            raise ValueError(f"n_fft={self.n_fft} must be >= win_length={self.win_length}")
        if not 0 <= self.f_min < self.f_max <= self.sample_rate / 2:
            raise ValueError(f"need 0 <= f_min < f_max <= {self.sample_rate / 2}")
        if self.normalization not in ("utterance", "global", "none"):
            raise ValueError(f"unknown normalization {self.normalization!r}")
        if self.mel_scale not in ("htk", "slaney"):
            raise ValueError(f"unknown mel_scale {self.mel_scale!r}")
        if self.window not in ("hann", "hamming"):
            raise ValueError(f"unknown window {self.window!r}")


def num_frames(num_samples, win_length: int = 400, hop_length: int = 160):
    #implements T = 1 + floor((N - L) / H) for N >= L, else 1 
    #a short input is zero-padded to one frame
    if isinstance(num_samples, int):
        return 1 + (max(num_samples, win_length) - win_length) // hop_length
    if isinstance(num_samples, Tensor):
        return 1 + (num_samples.clamp_min(win_length) - win_length).div(hop_length, rounding_mode="floor")
    import numpy as np
    return 1 + (np.maximum(num_samples, win_length) - win_length) // hop_length


# ------ mel filterbank
def _hz_to_mel(f: Tensor, scale: str) -> Tensor:
    if scale == "htk":
        return 2595.0 * torch.log10(1.0 + f / 700.0)
    #opted for linear below 1 kHz while logarithmic above
    f_sp, min_log_hz, logstep = 200.0 / 3, 1000.0, math.log(6.4) / 27.0
    mel = f / f_sp
    return torch.where(f >= min_log_hz, min_log_hz / f_sp + torch.log(f.clamp_min(1e-10) / min_log_hz) / logstep, mel)


def _mel_to_hz(m: Tensor, scale: str) -> Tensor:
    if scale == "htk":
        return 700.0 * (10.0 ** (m / 2595.0) - 1.0)
    f_sp, min_log_hz, logstep = 200.0 / 3, 1000.0, math.log(6.4) / 27.0
    min_log_mel = min_log_hz / f_sp
    return torch.where(m >= min_log_mel, min_log_hz * torch.exp(logstep * (m - min_log_mel)), f_sp * m)


def mel_frequencies(n_mels: int, f_min: float, f_max: float, mel_scale: str = "htk") -> Tensor:
    #filter edge/centre frequencies in Hz; filter j peaks at element j + 1
    lo, hi = (_hz_to_mel(torch.tensor(f, dtype=torch.float64), mel_scale) for f in (f_min, f_max))
    return _mel_to_hz(torch.linspace(lo, hi, n_mels + 2, dtype=torch.float64), mel_scale)


def mel_filterbank(n_freqs: int, f_min: float, f_max: float, n_mels: int, sample_rate: int, mel_scale: str = "htk") -> Tensor:
    #triangular mel filters with shape [n_freqs, n_mels]
    freqs = torch.linspace(0, sample_rate / 2, n_freqs, dtype=torch.float64)            # [n_freqs]
    f_pts = mel_frequencies(n_mels, f_min, f_max, mel_scale)                               # [n_mels + 2]
    f_diff = f_pts[1:] - f_pts[:-1]                                                        # [n_mels + 1]
    slopes = f_pts[None, :] - freqs[:, None]                                               # [n_freqs, n_mels + 2]
    down = -slopes[:, :-2] / f_diff[:-1]                                                   # rising edge
    up = slopes[:, 2:] / f_diff[1:]                                                        # falling edge
    return torch.clamp(torch.minimum(down, up), min=0.0).to(torch.float32)


# --------extractor
class FeatureExtractor(nn.Module):
    #waveform with shape [N] / [1, N] -> normalized log-mel features with shape [T, 80]

    def __init__(self, config: FeatureConfig = FeatureConfig()):
        super().__init__()
        config.validate()
        self.config = config
        L = config.win_length
        win_fn = torch.hann_window if config.window == "hann" else torch.hamming_window
        self.register_buffer("window", win_fn(L, periodic=True, dtype=torch.float32), persistent=False)
        self.register_buffer("fbank", mel_filterbank(config.n_freqs, config.f_min, config.f_max,
                                                     config.num_mel_bins, config.sample_rate,
                                                     config.mel_scale), persistent=False)
        mean = torch.zeros(config.num_mel_bins)
        std = torch.ones(config.num_mel_bins)
        if config.normalization == "global":
            if not config.cmvn_path or not Path(config.cmvn_path).exists():
                raise FileNotFoundError(f"normalization='global' needs cmvn_path; got {config.cmvn_path!r}. "
                                        "Compute it with compute_cmvn_stats() (in feature extraction file).")
            stats = json.loads(Path(config.cmvn_path).read_text())
            mean, std = torch.tensor(stats["mean"]), torch.tensor(stats["std"])
            if stats.get("feature_config") and _framing(stats["feature_config"]) != _framing(asdict(config)):
                raise ValueError("cmvn statistics were computed with a different feature configuration")
        self.register_buffer("cmvn_mean", mean.float())
        self.register_buffer("cmvn_std", std.float())

    @classmethod
    def from_data_config(cls, cfg: dict, repo_root: str | Path | None = None) -> "FeatureExtractor":
        return cls(FeatureConfig.from_data_config(cfg, repo_root))

    @property
    def num_mel_bins(self) -> int:
        return self.config.num_mel_bins

    @property
    def centre_frequencies(self) -> Tensor:
        #peak frequency in Hz of each 80 mel filter; shape [80]
        c = self.config
        return mel_frequencies(c.num_mel_bins, c.f_min, c.f_max, c.mel_scale)[1:-1].float()

    def num_frames(self, num_samples):
        return num_frames(num_samples, self.config.win_length, self.config.hop_length)

    # ---- stages
    def frames(self, waveform: Tensor) -> Tensor:
        #shape: [N] -> windowed frames [T, L]
        x = _as_mono(waveform).to(torch.float32)
        c = self.config
        if c.preemphasis > 0:
            x = torch.cat((x[:1], x[1:] - c.preemphasis * x[:-1]))
        if x.numel() < c.win_length:                       # shorter than one window: zero-pad to one frame
            x = torch.nn.functional.pad(x, (0, c.win_length - x.numel()))
        return x.unfold(0, c.win_length, c.hop_length) * self.window   # [T, L] 

    def power_spectrum(self, waveform: Tensor) -> Tensor:
        #shape: [N] -> |X(m, k)|^power, shape [T, n_fft // 2 + 1]
        spec = torch.fft.rfft(self.frames(waveform), n=self.config.n_fft, dim=-1)   # zero-pads L -> n_fft
        mag = spec.abs()
        return mag.pow(self.config.power) if self.config.power != 1.0 else mag

    def log_mel(self, waveform: Tensor) -> Tensor:
        #Un-normalized log-mel energies with shape [T, 80]
        mel = self.power_spectrum(waveform) @ self.fbank    # [T, K] @ [K, 80] -> [T, 80]
        return mel.clamp_min(self.config.log_floor).log()

    def normalize(self, feats: Tensor) -> Tensor:
        mode = self.config.normalization
        if mode == "utterance":
            mean = feats.mean(dim=0, keepdim=True)
            std = feats.std(dim=0, unbiased=False, keepdim=True)
            return (feats - mean) / std.clamp_min(1e-5)
        if mode == "global":
            return (feats - self.cmvn_mean) / self.cmvn_std.clamp_min(1e-5)
        return feats

    @torch.no_grad()
    def forward(self, waveform: Tensor) -> Tensor:
        return self.normalize(self.log_mel(waveform))


def _as_mono(waveform: Tensor) -> Tensor:
    if waveform.dim() == 2 and waveform.shape[0] == 1:
        waveform = waveform[0]
    if waveform.dim() != 1:
        raise ValueError(f"expected a mono waveform [N] or [1, N], got shape {tuple(waveform.shape)}")
    return waveform



def _framing(c: dict) -> tuple:
    keys = ("sample_rate", "num_mel_bins", "window_ms", "hop_ms", "n_fft", "window", "preemphasis",
            "power", "f_min", "f_max", "mel_scale", "log_floor")
    return tuple(c.get(k) for k in keys)


@torch.no_grad()
def compute_cmvn_stats(extractor: FeatureExtractor, waveforms: Iterable[Tensor]) -> dict:
    #per-channel mean / std of un-normalized log-mel features
    n, utts = 0, 0
    s1 = torch.zeros(extractor.num_mel_bins, dtype=torch.float64)
    s2 = torch.zeros_like(s1)
    for wav in waveforms:
        f = extractor.log_mel(wav).double()
        n += f.shape[0]
        s1 += f.sum(0)
        s2 += (f * f).sum(0)
        utts += 1
    mean = s1 / n
    std = (s2 / n - mean * mean).clamp_min(0).sqrt()
    return {"mean": mean.tolist(), "std": std.tolist(), "frames": n, "utterances": utts,
            "feature_config": asdict(extractor.config)}


# -------- SpecAugment
@dataclass
class SpecAugment:
    #use frequency and adaptive time masking on [T, F] features
    #Randomness comes from generator (if given) or torch's global RNG, DataLoader seeds this
    freq_masks: int = 2
    freq_mask_param: int = 27
    time_masks: int = 10
    time_mask_ratio: float = 0.05
    mask_value: float = 0.0

    @classmethod
    def from_data_config(cls, cfg: dict) -> "SpecAugment":
        return cls(**cfg["specaugment"])

    def sample_masks(self, T: int, F: int, generator: torch.Generator | None = None) -> dict:
        #returns {"freq": [(f0, f), ...], "time": [(t0, t), ...]} 
        def randint(hi: int) -> int:                      # uniform on {0, ..., hi}
            return int(torch.randint(0, hi + 1, (1,), generator=generator))
        freq = []
        for _ in range(self.freq_masks):
            f = min(randint(self.freq_mask_param), F)
            freq.append((randint(F - f), f))
        t_max = int(math.floor(self.time_mask_ratio * T))
        time = []
        for _ in range(self.time_masks):
            t = randint(t_max)
            time.append((randint(T - t), t))
        return {"freq": freq, "time": time}

    def apply_masks(self, features: Tensor, masks: dict) -> Tensor:
        out = features.clone()
        for f0, f in masks["freq"]:
            out[:, f0:f0 + f] = self.mask_value
        for t0, t in masks["time"]:
            out[t0:t0 + t, :] = self.mask_value
        return out

    def __call__(self, features: Tensor, generator: torch.Generator | None = None) -> Tensor:
        """``[T, F]`` -> masked copy ``[T, F]`` (the input is not modified)."""
        T, F = features.shape
        return self.apply_masks(features, self.sample_masks(T, F, generator))
