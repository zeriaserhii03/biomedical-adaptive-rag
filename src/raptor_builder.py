"""
Constructing a hierarchical evidence tree RAPTOR (Recursive Abstractive Processing
for Tree-Organized Retrieval) with support for Entity-Preserving (EP) recursive
summarization and layer-wise entity degradation tracking (L0 -> L1 -> L2).
"""

import argparse
import os
from typing import Any, Dict, List, Optional, Set

import numpy as np
from groq import Groq
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from tqdm import tqdm

from src.config import (
    DEFAULT_GROQ_MODEL,
    DEFAULT_SEED,
    DEFAULT_SPLITS_DIR,
    DEFAULT_TREES_DIR,
)
from src.embeddings import MedCPTEmbedder
from src.utils import clear_memory, get_logger, load_json, save_json

logger = get_logger("03_raptor_builder")


class HierarchicalClusterer:
    """Semantic clustering to group nodes within the same layer."""

    @staticmethod
    def cluster_nodes(
        embeddings: np.ndarray,
        target_cluster_size: int = 3,
        seed: int = DEFAULT_SEED,
    ) -> List[List[int]]:
        n_samples = len(embeddings)
        if n_samples == 0:
            return []
        if n_samples <= target_cluster_size:
            return [list(range(n_samples))]

        n_clusters = max(1, n_samples // target_cluster_size)

        try:
            gmm = GaussianMixture(
                n_components=n_clusters, covariance_type="diag", random_state=seed
            )
            labels = gmm.fit_predict(embeddings)
        except Exception:
            kmeans = KMeans(n_clusters=n_clusters, random_state=seed, n_init="auto")
            labels = kmeans.fit_predict(embeddings)

        clusters: List[List[int]] = [[] for _ in range(n_clusters)]
        for idx, lbl in enumerate(labels):
            clusters[int(lbl)].append(idx)

        return [c for c in clusters if c]


class Summarizer:
    """Tree node summarizer supporting E-A-R invariant preservation."""

    def __init__(self, preserve_ear: bool = False, model_id: Optional[str] = None):
        self.preserve_ear = preserve_ear
        self.model_id = model_id or os.environ.get("GROQ_MODEL", DEFAULT_GROQ_MODEL)
        self.api_key = os.environ.get("GROQ_API_KEY", "")
        self.client = Groq(api_key=self.api_key) if self.api_key else None
        if self.client is None:
            logger.warning("GROQ_API_KEY not set; Summarizer using deterministic extractive fallback.")

    @staticmethod
    def _format_invariants(triplets: List[Dict[str, Any]], max_triplets: int = 8) -> str:
        unique_trips: List[str] = []
        seen = set()
        for t in triplets:
            key = (t.get("subject", ""), t.get("predicate", ""), t.get("object", ""))
            if key not in seen and key[0] and key[2]:
                seen.add(key)
                attrs = ", ".join(t.get("attributes", []))
                attr_str = f" [Attributes: {attrs}]" if attrs else ""
                unique_trips.append(f"({key[0]} -> {key[1]} -> {key[2]}){attr_str}")

        if not unique_trips:
            return ""
        return (
            "\n[CRITICAL E-A-R INVARIANTS TO STRICTLY PRESERVE]:\n"
            + "\n".join(unique_trips[:max_triplets])
        )

    def summarize_cluster(
        self,
        texts: List[str],
        triplets: List[Dict[str, Any]],
    ) -> str:
        """Summarize a cluster of texts with optional E-A-R invariant enforcement."""
        combined_text = "\n---\n".join(texts)
        invariants_str = self._format_invariants(triplets) if self.preserve_ear else ""

        if self.client:
            prompt = (
                "You are an expert biomedical researcher synthesizing multiple evidence snippets.\n"
                "Synthesize the following biomedical snippets into a dense, highly factual summary.\n"
                f"{invariants_str}\n"
                "Rules:\n"
                "1. Keep all exact scientific terms, numerical values, percentages, dosages, and gene names.\n"
                "2. Do not generalize or omit specific findings.\n\n"
                f"Source Texts:\n{combined_text}\n\nSummary:"
            )
            try:
                resp = self.client.chat.completions.create(
                    model=self.model_id,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.0,
                    max_tokens=256,
                )
                return resp.choices[0].message.content.strip()
            except Exception as exc:
                logger.warning("Groq summarization failed (%s); using deterministic fallback.", exc)

        summary = "Synthesized summary: " + " ".join(t.split(".")[0] for t in texts if t)
        if invariants_str:
            summary += " " + invariants_str.replace("\n", " ")
        return summary


def evaluate_layer_degradation(
    parent_entities: Set[str], child_entities: Set[str]
) -> Dict[str, float]:
    """Measure entity degradation (Entity Coverage and Unsupported Entity Rate)."""
    if not child_entities:
        return {"entity_coverage": 1.0, "unsupported_rate": 0.0}
    retained = parent_entities.intersection(child_entities)
    ec = len(retained) / max(1, len(child_entities))
    unsupported = parent_entities.difference(child_entities)
    uer = len(unsupported) / max(1, len(parent_entities)) if parent_entities else 0.0
    return {"entity_coverage": round(ec, 4), "unsupported_rate": round(uer, 4)}


def build_tree_for_question(
    question_obj: Dict[str, Any],
    embedder: MedCPTEmbedder,
    summarizer: Summarizer,
) -> Dict[str, Any]:
    """
    Build a complete 3-level RAPTOR tree for a given question:
    Level 0 (Leaves) -> Level 1 -> Level 2 (Root).
    """
    snippets = question_obj.get("snippets", [])
    if not snippets:
        return {"level_0": [], "level_1": [], "level_2": [], "layer_metrics": {}}

    # 1. Level 0 (Leaves)
    l0_nodes: List[Dict[str, Any]] = []
    l0_texts: List[str] = []
    all_l0_entities: Set[str] = set()
    all_l0_triplets: List[Dict[str, Any]] = []

    for s_idx, snippet in enumerate(snippets):
        text = snippet.get("text", "")
        doc_url = snippet.get("document", "")
        ents = [e["text"].lower() for e in snippet.get("entities", [])]
        trips = snippet.get("triplets", [])
        all_l0_entities.update(ents)
        all_l0_triplets.extend(trips)

        l0_nodes.append(
            {
                "node_id": f"L0_{s_idx}",
                "text": text,
                "source_doc_ids": [doc_url] if doc_url else [],
                "entities": ents,
                "triplets": trips,
            }
        )
        l0_texts.append(text)

    # 2. Level 1 (Semantic Clusters)
    l0_embeddings = embedder.encode_articles(l0_texts)
    clusters = HierarchicalClusterer.cluster_nodes(l0_embeddings, target_cluster_size=3)

    l1_nodes: List[Dict[str, Any]] = []
    l1_texts: List[str] = []
    all_l1_entities: Set[str] = set()

    for c_idx, cluster_indices in enumerate(clusters):
        cluster_texts = [l0_texts[i] for i in cluster_indices]
        cluster_trips: List[Dict[str, Any]] = []
        cluster_docs: Set[str] = set()
        for i in cluster_indices:
            cluster_trips.extend(l0_nodes[i]["triplets"])
            cluster_docs.update(l0_nodes[i].get("source_doc_ids", []))

        summary_text = summarizer.summarize_cluster(cluster_texts, cluster_trips)
        l1_texts.append(summary_text)

        extracted_l1_ents = {e for e in all_l0_entities if e in summary_text.lower()}
        all_l1_entities.update(extracted_l1_ents)

        l1_nodes.append(
            {
                "node_id": f"L1_{c_idx}",
                "text": summary_text,
                "child_ids": [l0_nodes[i]["node_id"] for i in cluster_indices],
                "source_doc_ids": sorted(cluster_docs),
                "entities": sorted(extracted_l1_ents),
            }
        )

    # 3. Level 2 (Root)
    l2_nodes: List[Dict[str, Any]] = []
    extracted_l2_ents: Set[str] = set()
    if l1_texts:
        root_summary = summarizer.summarize_cluster(l1_texts, all_l0_triplets)
        extracted_l2_ents = {e for e in all_l0_entities if e in root_summary.lower()}
        all_l2_docs: Set[str] = set()
        for node in l1_nodes:
            all_l2_docs.update(node.get("source_doc_ids", []))

        l2_nodes.append(
            {
                "node_id": "L2_0",
                "text": root_summary,
                "child_ids": [n["node_id"] for n in l1_nodes],
                "source_doc_ids": sorted(all_l2_docs),
                "entities": sorted(extracted_l2_ents),
            }
        )

    metrics_l0_l1 = evaluate_layer_degradation(all_l1_entities, all_l0_entities)
    metrics_l1_l2 = evaluate_layer_degradation(extracted_l2_ents, all_l1_entities)

    return {
        "level_0": l0_nodes,
        "level_1": l1_nodes,
        "level_2": l2_nodes,
        "layer_metrics": {
            "L0_to_L1": metrics_l0_l1,
            "L1_to_L2": metrics_l1_l2,
        },
    }


def build_trees_file(
    input_path: str,
    output_path: str,
    preserve_ear: bool = False,
    force_rebuild: bool = False,
    embedder: Optional[MedCPTEmbedder] = None,
) -> None:
    """Build RAPTOR trees for all questions in an annotated BioASQ split."""
    if not os.path.exists(input_path):
        logger.error("Input file %s not found.", input_path)
        return

    if os.path.exists(output_path) and not force_rebuild:
        logger.info(
            "Found existing cached tree: %s. Skipping generation (use --force_rebuild to reset).",
            output_path,
        )
        return

    logger.info("Building tree (EP=%s): %s -> %s", preserve_ear, input_path, output_path)
    data = load_json(input_path)
    active_embedder = embedder or MedCPTEmbedder(load_query_encoder=False)
    summarizer = Summarizer(preserve_ear=preserve_ear)

    questions = data.get("questions", [])
    total_l0 = total_l1 = total_l2 = 0

    tree_label = os.path.basename(output_path).replace(".json", "")
    pbar = tqdm(questions, desc=f"Building Trees [{tree_label}]", unit="q", dynamic_ncols=True)
    for q in pbar:
        tree = build_tree_for_question(q, active_embedder, summarizer)
        q["raptor_tree"] = tree
        total_l0 += len(tree["level_0"])
        total_l1 += len(tree["level_1"])
        total_l2 += len(tree["level_2"])
        pbar.set_postfix(
            {"L0": len(tree["level_0"]), "L1": len(tree["level_1"]), "L2": len(tree["level_2"])}
        )

    save_json(data, output_path)
    logger.info("Trees saved to %s", output_path)
    logger.info("Total nodes: Level 0: %d, Level 1: %d, Level 2: %d", total_l0, total_l1, total_l2)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="RAPTOR Tree Builder with E-A-R invariant preservation."
    )
    parser.add_argument("--input", type=str, default=f"{DEFAULT_SPLITS_DIR}/test_ear.json")
    parser.add_argument("--output", type=str, default=f"{DEFAULT_TREES_DIR}/test_tree.json")
    parser.add_argument(
        "--preserve_ear", action="store_true", help="Enable explicit entity preservation (EP)"
    )
    parser.add_argument(
        "--build_both",
        action="store_true",
        help="Build Standard test tree, EP test tree, and dev tree in one pass",
    )
    parser.add_argument(
        "--force_rebuild",
        action="store_true",
        help="Force rebuild tree instead of reading from cache",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> None:
    args = build_parser().parse_args(argv)
    embedder = MedCPTEmbedder(load_query_encoder=False)

    if args.build_both:
        jobs = [
            (
                f"{DEFAULT_SPLITS_DIR}/test_ear.json",
                f"{DEFAULT_TREES_DIR}/test_tree_standard.json",
                False,
            ),
            (
                f"{DEFAULT_SPLITS_DIR}/test_ear.json",
                f"{DEFAULT_TREES_DIR}/test_tree_ep.json",
                True,
            ),
            (
                f"{DEFAULT_SPLITS_DIR}/dev_ear.json",
                f"{DEFAULT_TREES_DIR}/dev_tree.json",
                False,
            ),
        ]
        for in_path, out_path, ep_flag in jobs:
            build_trees_file(
                in_path,
                out_path,
                preserve_ear=ep_flag,
                force_rebuild=args.force_rebuild,
                embedder=embedder,
            )
    else:
        build_trees_file(
            args.input,
            args.output,
            preserve_ear=args.preserve_ear,
            force_rebuild=args.force_rebuild,
            embedder=embedder,
        )

    clear_memory()
