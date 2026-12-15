"""
Unified NCBI MedCPT embedding module supporting both article-only encoding
(for RAPTOR tree building) and dual-encoder query/article encoding (for retrieval).
"""

from typing import Any, List, Optional, Tuple

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from src.config import EMBEDDING_DIM, MEDCPT_ARTICLE_MODEL, MEDCPT_QUERY_MODEL
from src.utils import get_logger

logger = get_logger("embeddings")


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """L2-normalize rows of a 2D array safely without dividing by zero."""
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return vectors / norms


class MedCPTEmbedder:
    """Manage NCBI MedCPT encoders with batched CLS pooling and L2 normalization."""

    def __init__(
        self,
        article_model_name: str = MEDCPT_ARTICLE_MODEL,
        query_model_name: str = MEDCPT_QUERY_MODEL,
        load_query_encoder: bool = True,
        device: Optional[str] = None,
        batch_size: int = 16,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.article_model_name = article_model_name
        self.query_model_name = query_model_name
        self.batch_size = batch_size

        self.q_tok: Optional[Any] = None
        self.q_model: Optional[Any] = None
        if load_query_encoder:
            self.q_tok, self.q_model = self._load_single_encoder(self.query_model_name)

        self.a_tok, self.a_model = self._load_single_encoder(self.article_model_name)

    def _load_single_encoder(self, model_name: str) -> Tuple[Any, Any]:
        logger.info("Loading encoder: %s on %s...", model_name, self.device)
        tok = AutoTokenizer.from_pretrained(model_name)
        model = AutoModel.from_pretrained(model_name).to(self.device)
        model.eval()
        return tok, model

    def _encode_with_model(
        self,
        texts: List[str],
        tokenizer: Any,
        model: Any,
        max_length: int,
    ) -> np.ndarray:
        if not texts:
            return np.empty((0, EMBEDDING_DIM), dtype=np.float32)

        batches = []
        with torch.no_grad():
            for i in range(0, len(texts), self.batch_size):
                batch = texts[i : i + self.batch_size]
                inputs = tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                    return_tensors="pt",
                ).to(self.device)
                outputs = model(**inputs)
                emb = outputs.last_hidden_state[:, 0, :].cpu().numpy()
                batches.append(l2_normalize(emb))
        return np.vstack(batches)

    def encode_queries(self, queries: List[str]) -> np.ndarray:
        """Encode biomedical queries using MedCPT-Query-Encoder."""
        if self.q_model is None or self.q_tok is None:
            raise RuntimeError("Query encoder was not loaded (set load_query_encoder=True).")
        return self._encode_with_model(queries, self.q_tok, self.q_model, max_length=128)

    def encode_articles(self, articles: List[str]) -> np.ndarray:
        """Encode biomedical passages/nodes using MedCPT-Article-Encoder."""
        return self._encode_with_model(articles, self.a_tok, self.a_model, max_length=512)

    def embed_texts(self, texts: List[str]) -> np.ndarray:
        """Alias for encode_articles."""
        return self.encode_articles(texts)
