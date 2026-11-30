"""Transcribe audio files with a trained Conformer Small checkpoint

python scripts/predict.py path/to/audio.flac
python scripts/predict.py --checkpoint outputs/checkpoint/best.pt audio.flac"""
import argparse
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from conformer_asr.config import load_all
from conformer_asr.data.dataset import load_waveform
from conformer_asr.data.feature_extractor import FeatureExtractor
from conformer_asr.data.tokenizer import Tokenizer
from conformer_asr.evaluation import GreedyRNNTDecoder
from conformer_asr.evaluation.evaluator import load_model

@torch.inference_mode()
def transcribe(path, feature_extractor, decoder, sample_rate, device):
    waveform = load_waveform(path, sample_rate) # [N] samples, mono, resampled if needed
    features = feature_extractor(waveform) # [T, 80]
    if features.shape[-1] != 80:
        raise ValueError(f"expected [T, 80] features, got {tuple(features.shape)}")
    features = features[None].to(device) # [1, T, 80]: a batch of one
    lengths = torch.tensor([features.shape[1]], device=device)
    return decoder.decode_features(features, lengths)[0]

def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("audio", nargs="+", help="audio file(s) to transcribe")
    parser.add_argument("--checkpoint", help="default: <checkpoint_dir>/best.pt")
    parser.add_argument("--config-dir", default=str(REPO / "configs"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    configs = load_all(args.config_dir)
    data_cfg, eval_cfg = configs["data"], configs["evaluation"]
    checkpoint = Path(args.checkpoint or Path(configs["training"]["checkpoint_dir"]) / "best.pt")
    if not checkpoint.is_absolute():
        checkpoint = REPO / checkpoint

    device = torch.device(args.device)
    tokenizer = Tokenizer.from_config(data_cfg, repo_root=REPO)
    model, _ = load_model(checkpoint, configs["model"], tokenizer, device)
    feature_extractor = FeatureExtractor.from_data_config(data_cfg, repo_root=REPO)
    decoder = GreedyRNNTDecoder(model, tokenizer, eval_cfg["max_symbols_per_frame"])

    for path in args.audio:
        result = transcribe(path, feature_extractor, decoder, data_cfg["sample_rate"], device)
        print(f"{Path(path).name}: {result['text']}")

if __name__ == "__main__":
    main()