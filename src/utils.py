"""
Shared utilities for logging, safe JSON I/O, PMID parsing, and memory cleanup.
"""

import gc
import json
import logging
import os
import sys
from typing import Any, List


def get_logger(name: str) -> logging.Logger:
    """Create or retrieve a consistently formatted stdout logger."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        formatter = logging.Formatter("[%(name)s] %(message)s")
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


def ensure_parent_dir(file_path: str) -> None:
    """Create parent directory for file_path if one is specified."""
    parent = os.path.dirname(file_path)
    if parent:
        os.makedirs(parent, exist_ok=True)


def load_json(path: str) -> Any:
    """Load UTF-8 JSON file."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(data: Any, path: str, indent: int = 2) -> None:
    """Save data to a UTF-8 JSON file, creating parent directories safely."""
    ensure_parent_dir(path)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=indent, ensure_ascii=False)


def extract_pmid(doc_url: str) -> str:
    """Extract PubMed ID from a PubMed URL or raw ID string."""
    return str(doc_url).rstrip("/").split("/")[-1]


def flatten_exact_answer(exact_ans: Any) -> List[str]:
    """Normalize BioASQ exact_answer (str, list, or nested list) to a flat list of strings."""
    if isinstance(exact_ans, list):
        flat: List[str] = []
        for item in exact_ans:
            if isinstance(item, list):
                flat.extend(str(x) for x in item)
            else:
                flat.append(str(item))
        return flat
    if exact_ans is not None:
        return [str(exact_ans)]
    return []


def clear_memory() -> None:
    """Release CUDA cache (if torch is loaded) and trigger Python garbage collection."""
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None and torch_mod.cuda.is_available():
        torch_mod.cuda.empty_cache()
    gc.collect()
