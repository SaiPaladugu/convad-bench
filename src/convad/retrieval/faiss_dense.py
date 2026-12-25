"""FAISS inner-product dense catalog index powered by Alibaba-NLP/gte-modernbert-base (SDPA)."""

from __future__ import annotations

import os
import certifi

os.environ.setdefault("SSL_CERT_FILE", certifi.where())
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import faiss
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoModel, AutoTokenizer


class DenseCatalogIndex:
    def __init__(
        self,
        sku_ids: Sequence[str],
        text_cards: Sequence[str],
        model_id: str = "Alibaba-NLP/gte-modernbert-base",
        cache_npy: Optional[Path] = None,
        device: str = "cuda",
        batch_size: int = 64,
    ) -> None:
        self.sku_ids = list(sku_ids)
        self.model_id = model_id
        self.device = device if torch.cuda.is_available() else "cpu"

        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        cfg = AutoConfig.from_pretrained(model_id)
        if hasattr(cfg, "reference_compile"):
            cfg.reference_compile = False
        self.model = AutoModel.from_pretrained(
            model_id,
            config=cfg,
            dtype=torch.float16 if self.device == "cuda" else torch.float32,
            attn_implementation="sdpa",
            use_kernels=False,
        ).to(self.device).eval()

        if cache_npy is not None and cache_npy.exists():
            embs = np.load(cache_npy).astype(np.float32)
            if embs.shape[0] != len(self.sku_ids):
                embs = self.encode_texts(text_cards, batch_size=batch_size, max_length=160)
                cache_npy.parent.mkdir(parents=True, exist_ok=True)
                np.save(cache_npy, embs)
        else:
            embs = self.encode_texts(text_cards, batch_size=batch_size, max_length=160)
            if cache_npy is not None:
                cache_npy.parent.mkdir(parents=True, exist_ok=True)
                np.save(cache_npy, embs)

        self.dim = embs.shape[1]
        self.index = faiss.IndexFlatIP(self.dim)
        self.index.add(np.ascontiguousarray(embs, dtype=np.float32))

    @torch.inference_mode()
    def encode_texts(
        self,
        texts: Sequence[str],
        batch_size: int = 64,
        max_length: int = 256,
    ) -> np.ndarray:
        chunks: List[np.ndarray] = []
        for start in range(0, len(texts), batch_size):
            batch = list(texts[start : start + batch_size])
            enc = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            ).to(self.device)
            out = self.model(**enc)
            # gte-modernbert uses CLS token representation normalized to unit L2 sphere
            cls_emb = out.last_hidden_state[:, 0, :].float()
            cls_emb = F.normalize(cls_emb, p=2, dim=-1)
            chunks.append(cls_emb.cpu().numpy())
        return np.vstack(chunks).astype(np.float32)

    def search_embedding(self, q_emb: np.ndarray, top_k: int = 20) -> List[Tuple[str, float]]:
        q = np.ascontiguousarray(q_emb.reshape(1, -1), dtype=np.float32)
        scores, idxs = self.index.search(q, min(top_k, len(self.sku_ids)))
        return [
            (self.sku_ids[int(i)], float(s))
            for i, s in zip(idxs[0], scores[0])
            if int(i) >= 0
        ]

    def search(self, query: str, top_k: int = 20, max_length: int = 256) -> List[Tuple[str, float]]:
        q_emb = self.encode_texts([query], batch_size=1, max_length=max_length)[0]
        return self.search_embedding(q_emb, top_k=top_k)
