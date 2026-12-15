"""
Loading, schema verification, and isolated splitting of BioASQ (Task B) data.

Generates disjoint Train / Dev / Test splits at the question level to prevent
context leakage across partitions.
"""

import argparse
import os
from typing import Any, Dict, List, Optional, Tuple

from sklearn.model_selection import train_test_split

from src.config import DEFAULT_RAW_DATA, DEFAULT_SEED, DEFAULT_SPLITS_DIR
from src.utils import get_logger, load_json, save_json

logger = get_logger("01_data_loader")


def load_dataset(input_file: str) -> List[Dict[str, Any]]:
    """Load BioASQ Task B JSON dataset."""
    if not os.path.exists(input_file):
        raise FileNotFoundError(
            f"[01_data_loader] File {input_file} not found. "
            "Place the BioASQ dataset in the specified directory."
        )
    logger.info("Reading file: %s...", input_file)
    data = load_json(input_file)
    questions = data.get("questions", [])
    logger.info("Loaded %d questions from %s.", len(questions), input_file)
    return questions


def split_dataset(
    questions: List[Dict[str, Any]],
    train_ratio: float = 0.6,
    dev_ratio: float = 0.2,
    test_ratio: float = 0.2,
    seed: int = DEFAULT_SEED,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Strict question-level splitting without context leakage."""
    total_ratio = train_ratio + dev_ratio + test_ratio
    if abs(total_ratio - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0, got {total_ratio:.4f}")
    if len(questions) < 3:
        raise ValueError(f"At least 3 questions are required to split, got {len(questions)}")

    train_dev, test = train_test_split(
        questions, test_size=test_ratio, random_state=seed, shuffle=True
    )
    relative_dev = dev_ratio / (train_ratio + dev_ratio)
    train, dev = train_test_split(
        train_dev, test_size=relative_dev, random_state=seed, shuffle=True
    )
    return train, dev, test


def save_splits(
    train: List[Dict[str, Any]],
    dev: List[Dict[str, Any]],
    test: List[Dict[str, Any]],
    out_dir: str,
) -> None:
    """Persist train, dev, and test splits as BioASQ-formatted JSON files."""
    os.makedirs(out_dir, exist_ok=True)
    for split_name, split_data in (("train", train), ("dev", dev), ("test", test)):
        out_path = os.path.join(out_dir, f"{split_name}.json")
        save_json({"questions": split_data}, out_path)
        logger.info("%s split saved: %d questions -> %s", split_name.upper(), len(split_data), out_path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="BioASQ Data Loader & Splitter.")
    parser.add_argument(
        "--input", type=str, default=DEFAULT_RAW_DATA, help="Path to raw BioASQ JSON dataset"
    )
    parser.add_argument(
        "--out_dir", type=str, default=DEFAULT_SPLITS_DIR, help="Directory for dataset splits"
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Random seed")
    parser.add_argument(
        "--limit", type=int, default=0, help="Limit number of questions (0 = all questions)"
    )
    return parser


def main(argv: Optional[List[str]] = None) -> None:
    args = build_parser().parse_args(argv)
    questions = load_dataset(args.input)
    if args.limit > 0 and len(questions) > args.limit:
        logger.info("Applied limit: selecting first %d questions out of %d.", args.limit, len(questions))
        questions = questions[: args.limit]

    train, dev, test = split_dataset(questions, seed=args.seed)
    save_splits(train, dev, test, args.out_dir)
