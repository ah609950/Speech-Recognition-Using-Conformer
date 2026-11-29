from __future__ import annotations

import hashlib
import tempfile
from pathlib import Path
from typing import Iterable, Sequence

import sentencepiece as spm

BLANK_PIECE = "<blank>"
UNK_PIECE = "<unk>"

class Tokenizer:
    #encode(text) -> list[int] and decode(ids) -> str around a frozen SentencePiece model

    def __init__(self, model_path: str | Path, *, blank_id: int = 0, unk_id: int = 1, pad_id: int | None = None):
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"{self.model_path} not found: fit it in data exploration or train tokenizer files")
        self._proto = self.model_path.read_bytes()
        self._sp = spm.SentencePieceProcessor(model_proto=self._proto)
        self.blank_id = blank_id
        self.unk_id = unk_id
        self.pad_id = blank_id if pad_id is None else pad_id
        self._check()

    @classmethod
    def from_config(cls, cfg: dict, repo_root: str | Path = ".") -> "Tokenizer":
        return cls(Path(repo_root) / cfg["tokenizer_path"], blank_id=cfg["blank_id"],
                   unk_id=cfg["unk_id"], pad_id=cfg.get("pad_id"))

    @classmethod
    def from_proto(cls, proto: bytes, *, blank_id: int = 0, unk_id: int = 1, pad_id: int | None = None) -> "Tokenizer":
        #rebuild from saved model
        tok = cls.__new__(cls)
        tok.__setstate__({"model_path": Path("<checkpoint>"), "_proto": proto, "blank_id": blank_id,
                          "unk_id": unk_id, "pad_id": blank_id if pad_id is None else pad_id})
        tok._check()
        return tok
    
    def state_dict(self) -> dict:
        #everything needed to save a model to rebuild later if needed
        return {"proto": self._proto, "md5": hashlib.md5(self._proto).hexdigest(), "model_path": str(self.model_path),
                "blank_id": self.blank_id, "unk_id": self.unk_id, "pad_id": self.pad_id, "vocab_size": self.vocab_size}

    def _check(self) -> None:
        sp = self._sp
        if sp.id_to_piece(self.blank_id) != BLANK_PIECE or sp.pad_id() != self.blank_id:
            raise ValueError(f"id {self.blank_id} must be the SentencePiece pad piece {BLANK_PIECE!r}, "
                             f"found {sp.id_to_piece(self.blank_id)!r}")
        if sp.unk_id() != self.unk_id:
            raise ValueError(f"unk id is {sp.unk_id()}, config says {self.unk_id}")
        if sp.bos_id() != -1 or sp.eos_id() != -1:
            raise ValueError("the tokenizer must not define BOS/EOS (RNN-T uses the blank as start symbol)")

    # pickling 
    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        del state["_sp"]
        return state

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)
        self._sp = spm.SentencePieceProcessor(model_proto=self._proto)

    #sizes and lookups 
    @property
    def vocab_size(self) -> int:
        #number of output classes V, blank included, -> 1024)
        return self._sp.get_piece_size()

    def __len__(self) -> int:
        return self.vocab_size

    def id_to_piece(self, ids):
        return self._sp.id_to_piece(ids)

    def piece_to_id(self, pieces):
        return self._sp.piece_to_id(pieces)

    #  text <-> ids
    @staticmethod
    def normalize(text: str) -> str:
        # upper-case and collapse whitespace
        return " ".join(text.upper().split())

    def encode(self, text: str | Sequence[str]) -> list[int] | list[list[int]]:
        #text (or list of texts) -> word-piece IDs
        if isinstance(text, str):
            return self._sp.encode(self.normalize(text))
        return self._sp.encode([self.normalize(t) for t in text])

    def encode_as_pieces(self, text: str) -> list[str]:
        return self._sp.encode(self.normalize(text), out_type=str)

    def decode(self, ids: Iterable[int]) -> str:
        #IDs (list, NumPy array or 1-D tensor) -> text
        if hasattr(ids, "tolist"):
            ids = ids.tolist()
        drop = {self.blank_id, self.pad_id}
        return self._sp.decode([int(i) for i in ids if int(i) not in drop and int(i) >= 0])

    def decode_batch(self, ids, lengths=None) -> list[str]:
        #padded [B, U] IDs (+ optional [B] lengths) -> list of B strings
        rows = ids.tolist() if hasattr(ids, "tolist") else list(ids)
        if lengths is not None:
            lengths = lengths.tolist() if hasattr(lengths, "tolist") else list(lengths)
            rows = [r[:n] for r, n in zip(rows, lengths)]
        return [self.decode(r) for r in rows]


def train_tokenizer(texts: Iterable[str], model_path: str | Path, *, model_type: str = "unigram",
                    vocab_size: int = 1024, character_coverage: float = 1.0,
                    normalization_rule_name: str = "identity", seed: int = 0,
                    blank_id: int = 0, unk_id: int = 1) -> Path:
    #Fit the SentencePiece model on ``texts`` (training only) and write .model/.vocab
    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    spm.set_random_generator_seed(seed)
    with tempfile.TemporaryDirectory() as tmp:
        corpus = Path(tmp) / "train_text.txt"
        corpus.write_text("\n".join(texts) + "\n")
        spm.SentencePieceTrainer.train(
            input=str(corpus), model_prefix=str(model_path.with_suffix("")),
            model_type=model_type, vocab_size=vocab_size, character_coverage=character_coverage,
            normalization_rule_name=normalization_rule_name,
            pad_id=blank_id, pad_piece=BLANK_PIECE, unk_id=unk_id, unk_piece=UNK_PIECE,
            bos_id=-1, eos_id=-1, input_sentence_size=0, minloglevel=2,
        )
    return model_path
