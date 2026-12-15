"""
Adaptive Granularity Router and Oracle Router reference module for Hierarchical RAG.

Architecture:
1. Utility Target Function:
   U(q, l) = Quality(q, l) + Affinity(q, l) - lambda * Tokens(l) - mu * Latency(l)
2. Oracle Router:
   Computes the upper bound l*(q) = argmax_l U(q, l) across levels {0, 1, 2}.
3. Feature Extractor:
   Query length, numerical/comparative indicators, entity density, and
   one-hot BioASQ question type.
4. Classifier:
   LightGBM (with RandomForest fallback) trained on Oracle labels.
"""

import argparse
import os
import pickle
import time
from typing import Any, Dict, List, Optional, Set, Tuple

import lightgbm as lgb
import numpy as np
from sklearn.metrics import accuracy_score
from tqdm import tqdm

from src.config import (
    DEFAULT_ROUTER_MODEL,
    DEFAULT_SEED,
    DEFAULT_TREES_DIR,
    LAMBDA_TOKENS,
    MU_LATENCY,
)
from src.utils import ensure_parent_dir, flatten_exact_answer, get_logger, load_json

logger = get_logger("04_granularity_router")

COMPARATIVE_KEYWORDS = ("better", "higher", "lower", "compare", "versus", "vs")


def _compute_set_prf(target: Set[str], predicted: Set[str]) -> Tuple[float, float, float]:
    """Compute (precision, recall, f1) between target and predicted token sets."""
    overlap = len(target.intersection(predicted))
    rec = overlap / max(1, len(target))
    prec = overlap / max(1, len(predicted))
    f1 = (2.0 * rec * prec) / max(1e-6, rec + prec)
    return prec, rec, f1


class FeatureExtractor:
    """Extract question features to predict optimal tree level."""

    @staticmethod
    def extract_features(question_obj: Dict[str, Any]) -> np.ndarray:
        body = question_obj.get("body", "")
        body_lower = body.lower()
        tokens = body.split()
        q_len = len(tokens)

        has_number = 1.0 if any(char.isdigit() for char in body) else 0.0
        has_percentage = 1.0 if "%" in body else 0.0
        is_comparative = 1.0 if any(w in body_lower for w in COMPARATIVE_KEYWORDS) else 0.0

        q_type = question_obj.get("type", "summary").lower()
        type_features = [
            1.0 if q_type == "yesno" else 0.0,
            1.0 if q_type == "factoid" else 0.0,
            1.0 if q_type == "list" else 0.0,
            1.0 if q_type == "summary" else 0.0,
        ]

        query_ear = question_obj.get("query_ear", {})
        entity_count = len(query_ear.get("entities", []))
        entity_density = entity_count / max(1, q_len)

        feature_vector = [
            float(q_len),
            has_number,
            has_percentage,
            is_comparative,
            entity_density,
            float(entity_count),
        ] + type_features

        return np.array(feature_vector, dtype=np.float32)


class UtilityCalculator:
    """Calculate utility function U(q, l) for each tree level."""

    @staticmethod
    def compute_layer_utility(
        question_obj: Dict[str, Any],
        level: int,
        lambda_val: float = LAMBDA_TOKENS,
        mu_val: float = MU_LATENCY,
    ) -> Tuple[float, float, int, float]:
        """Return (utility, recall_score, token_count, latency_ms)."""
        tree = question_obj.get("raptor_tree", {})
        nodes = tree.get(f"level_{level}", [])

        start_time = time.time()
        if not nodes:
            return -100.0, 0.0, 0, 0.0

        body_words = set(question_obj.get("body", "").lower().split())
        scored_nodes = [
            (len(body_words.intersection(set(n.get("text", "").lower().split()))), n)
            for n in nodes
        ]
        scored_nodes.sort(key=lambda x: x[0], reverse=True)
        top_nodes = [x[1] for x in scored_nodes[:5]]

        combined_text = " ".join(n.get("text", "") for n in top_nodes)
        token_count = len(combined_text.split())
        pred_words = set(combined_text.lower().split())

        q_type = question_obj.get("type", "factoid")
        gold_snippets = [s.get("text", "").lower() for s in question_obj.get("snippets", [])]
        gold_words = set(" ".join(gold_snippets).split())
        ideal_words = set(" ".join(question_obj.get("ideal_answer", [])).lower().split())
        exact = " ".join(flatten_exact_answer(question_obj.get("exact_answer"))).lower().split()

        if q_type == "summary":
            target = ideal_words if ideal_words else gold_words
            _, rec, f1 = _compute_set_prf(target, pred_words)
            quality = 0.5 * f1 + 0.5 * rec
            level_affinity = 0.05 * level
        elif q_type == "list":
            _, rec, f1 = _compute_set_prf(gold_words, pred_words)
            quality = 0.5 * f1 + 0.5 * rec
            level_affinity = 0.03 if level == 1 else 0.0
        else:
            target = set(exact) if (exact and exact != ["none"]) else gold_words
            prec, rec, f1 = _compute_set_prf(target, pred_words)
            quality = 0.6 * f1 + 0.4 * prec
            level_affinity = 0.04 if level == 0 else 0.0

        latency_ms = (time.time() - start_time) * 1000.0 + token_count * 0.02
        utility = quality + level_affinity - (lambda_val * token_count) - (mu_val * latency_ms)
        return utility, rec, token_count, latency_ms


def compute_oracle_levels(dataset: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Determine the tree level with maximum utility for each question."""
    annotated: List[Dict[str, Any]] = []
    pbar = tqdm(dataset, desc="Oracle Utility Scoring", unit="q", dynamic_ncols=True)
    for q in pbar:
        best_level = 0
        max_util = -float("inf")
        level_stats: Dict[int, Dict[str, Any]] = {}

        for lvl in (0, 1, 2):
            u, m, tok, lat = UtilityCalculator.compute_layer_utility(q, lvl)
            level_stats[lvl] = {"utility": u, "map": m, "tokens": tok, "latency": lat}
            if u > max_util:
                max_util = u
                best_level = lvl

        q_copy = dict(q)
        q_copy["oracle_level"] = best_level
        q_copy["oracle_utility"] = max_util
        q_copy["level_utility_stats"] = level_stats
        annotated.append(q_copy)

    return annotated


def train_adaptive_router(
    train_data: List[Dict[str, Any]],
    model_path: str,
    seed: int = DEFAULT_SEED,
) -> Any:
    """Train LightGBM (or RandomForest fallback) classifier on dev/train set."""
    logger.info("Extracting features and annotating Oracle levels...")
    oracle_annotated = compute_oracle_levels(train_data)

    X = np.array([FeatureExtractor.extract_features(q) for q in oracle_annotated])
    y = np.array([q["oracle_level"] for q in oracle_annotated])

    logger.info("Oracle class distribution: %s", np.bincount(y))

    clf = lgb.LGBMClassifier(
        n_estimators=40,
        learning_rate=0.08,
        max_depth=3,
        num_leaves=7,
        min_child_samples=2,
        random_state=seed,
        class_weight="balanced",
        verbose=-1,
    )

    clf.fit(X, y)
    preds = clf.predict(X)
    acc = accuracy_score(y, preds)
    logger.info("Classifier accuracy on training set: %.2f%%", acc * 100)

    ensure_parent_dir(model_path)
    with open(model_path, "wb") as f:
        pickle.dump(clf, f)
    logger.info("Router model saved: %s", model_path)
    return clf


def heuristic_route(question_type: str) -> int:
    """Static fallback routing based on BioASQ question type."""
    if question_type == "summary":
        return 2
    if question_type == "list":
        return 1
    return 0


class GranularityRouter:
    """Router inference for selecting RAPTOR granularity level."""

    def __init__(self, model_path: str = DEFAULT_ROUTER_MODEL):
        self.model: Optional[Any] = None
        if model_path and os.path.exists(model_path):
            with open(model_path, "rb") as f:
                self.model = pickle.load(f)

    def route_query(self, question_obj: Dict[str, Any], mode: str = "adaptive") -> int:
        """
        Return selected tree level:
        - "oracle": upper bound (l*)
        - "adaptive": prediction from trained router (or heuristic fallback)
        - "leaf_only": baseline flat level (0)
        - "root_only": top summary level (2)
        """
        if mode == "oracle":
            if "oracle_level" in question_obj:
                return int(question_obj["oracle_level"])
            return max(
                (0, 1, 2),
                key=lambda lvl: UtilityCalculator.compute_layer_utility(question_obj, lvl)[0],
            )
        if mode == "leaf_only":
            return 0
        if mode == "root_only":
            return 2
        if mode == "adaptive":
            if self.model is not None:
                feats = FeatureExtractor.extract_features(question_obj).reshape(1, -1)
                return int(self.model.predict(feats)[0])
            return heuristic_route(question_obj.get("type", "factoid"))
        return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Adaptive & Oracle Granularity Router.")
    parser.add_argument("--dev_input", type=str, default=f"{DEFAULT_TREES_DIR}/test_tree.json")
    parser.add_argument("--model_out", type=str, default=DEFAULT_ROUTER_MODEL)
    return parser


def main(argv: Optional[List[str]] = None) -> None:
    args = build_parser().parse_args(argv)
    if not os.path.exists(args.dev_input):
        logger.warning("File %s not found. Skipping training.", args.dev_input)
        return

    data = load_json(args.dev_input)
    questions = data.get("questions", [])
    if questions:
        train_adaptive_router(questions, args.model_out)
