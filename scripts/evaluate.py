"""Evaluate a trained checkpoint: corpus WER/CER on Librispeech splits

Development splits: python scripts/evaluate.py
Quick smoke test: python scripts/evaluate.py --splits dev-clean --limit-batches 3
Final test numbers: python scripts/evaluate.py --include-test"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1] # scripts/ -> repo root
sys.path.insert(0, str(REPO / "src")) # so no PYTHONPATH is needed

from conformer_asr.config import load_all
from conformer_asr.data.dataloader import create_dataloader
from conformer_asr.data.tokenizer import Tokenizer
from conformer_asr.evaluation import GreedyRNNTDecoder, evaluate
from conformer_asr.models.conformer import ConformerTransducer

def load_model(checkpoint_path, model_cfg, tokenizer, device):
    """Rebuild the model exactly as in training, then load the trained weights"""
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = ConformerTransducer.from_config(model_cfg, tokenizer.vocab_size, tokenizer.blank_id)
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    info = {
        "checkpoint": str(checkpoint_path),
        "global_step": ckpt.get("global_step"),
        "epoch": ckpt.get("epoch"),
        "val_wer_at_save": ckpt.get("val_wer"),
        "parameters": sum(p.numel() for p in model.parameters()),
    }
    return model, info

def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config-dir", default=str(REPO / "configs"))
    parser.add_argument("--checkpoint", help="default: evaluation.yaml, else <checkpoint_dir>/best.pt")
    parser.add_argument("--splits", nargs="+", help="override the development splits")
    parser.add_argument("--include-test", action="store_true",
                        help="also evaluate held-out test splits")
    parser.add_argument("--limit-batches", type=int, help="smoke test: decode only the first N batches")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    # 1. configs
    configs = load_all(args.config_dir)
    data_cfg, model_cfg = configs["data"], configs["model"]
    train_cfg, eval_cfg = configs["training"], configs["evaluation"]

    # 2. which checkpoint
    checkpoint = Path(args.checkpoint or eval_cfg.get("checkpoint")
                      or Path(train_cfg["checkpoint_dir"]) / "best.pt")
    if not checkpoint.is_absolute():
        checkpoint = REPO / checkpoint

    # 3. which splits
    held_out = set(eval_cfg["held_out_splits"])
    splits = list(args.splits or eval_cfg["development_splits"])
    if held_out & set(splits) and not args.include_test:
        parser.error(f"{sorted(held_out & set(splits))} are test splits, "
                     "use --include-test only for the final, already selected checkpoint")
    if args.include_test:
        splits += [s for s in eval_cfg["held_out_splits"] if s not in splits]

    # 4. tokenizer, model, decoder
    device = torch.device(args.device)
    tokenizer = Tokenizer.from_config(data_cfg, repo_root=REPO)
    model, info = load_model(checkpoint, model_cfg, tokenizer, device)
    print(f"Loaded {checkpoint.name}: step: {info['global_step']}, "
          f"{info['parameters'] / 1e6:.2f}M parameters, device {device}")
    decoder = GreedyRNNTDecoder(model, tokenizer, eval_cfg["max_symbols_per_frame"])

    # 5. evaluate each split
    tag = checkpoint.stem + ("_smoke" if args.limit_batches else "")
    out_dir = REPO / eval_cfg["output_dir"]
    for split in splits:
        loader = create_dataloader([split], data_cfg=data_cfg, train=False, repo_root=REPO,
                                   tokenizer=tokenizer, batch_size=eval_cfg["batch_size"],
                                   num_workers=eval_cfg["num_workers"])
        batches = itertools.islice(loader, args.limit_batches) if args.limit_batches else loader
        r = evaluate(model, decoder, batches, device, out_dir, split, tag=tag)
        s, d, i = (r["word_error_counts"][k] for k in ("substitutions", "deletions", "insertions"))
        print(f"{split:>10}: WER {100 * r['wer']:6.2f}% CER {100 * r['cer']:6.2f}% "
              f"({r['utterances']} utts, {r['reference_words']} words, S/D/I {s}/{d}/{i})")
        
    # 6. record which checkpoint produced these numbers
    (out_dir / "metrics").mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics" / f"run_info_{tag}.json").write_text(json.dumps(info, indent=2))

if __name__ == "__main__":
    main()