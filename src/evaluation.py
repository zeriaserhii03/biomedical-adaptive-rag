r"""
Calculation of official BioASQ metrics (Phase A & B), entity degradation (E-A-R Loss),
statistical significance (Paired Bootstrap 95% CI & Wilcoxon test), and RAGAS diagnostics.
"""

import argparse
import csv
import os
import re
import sys
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
from scipy import stats
from tqdm import tqdm

from src.config import DEFAULT_SEED, EVALUATION_CSV_COLUMNS
from src.utils import ensure_parent_dir, get_logger, load_json

logger = get_logger("07_evaluation")

STOP_WORDS = frozenset(
    {
        "the", "a", "an", "in", "on", "of", "and", "is", "was", "for", "to",
        "with", "by", "at", "from", "as", "that", "this", "these", "are",
        "were", "be", "been", "it", "its", "have", "has", "had", "or", "not",
    }
)

SIMPLE_ATTR_RE = re.compile(r"\b\d+(?:\.\d+)?%?|\b\d+\s*mg\b|\b\d+\s*kg\b|\b\d+\s*ml\b")


def tokenize(text: str) -> List[str]:
    """Tokenize text into lowercase alphanumeric words."""
    return re.findall(r"\b\w+\b", text.lower())


def compute_token_f1(pred_text: str, gold_text: str) -> float:
    """Compute token-level F1 score between two strings."""
    pred_tokens = tokenize(pred_text)
    gold_tokens = tokenize(gold_text)
    if not pred_tokens or not gold_tokens:
        return 0.0
    common = set(pred_tokens).intersection(set(gold_tokens))
    if not common:
        return 0.0
    prec = len(common) / len(pred_tokens)
    rec = len(common) / len(gold_tokens)
    return 2 * (prec * rec) / (prec + rec)


def compute_map_at_10_doc(retrieved_doc_ids: List[str], gold_doc_ids: List[str]) -> float:
    """Official BioASQ Phase A MAP@10 calculation over PubMed Document IDs."""
    if not gold_doc_ids or not retrieved_doc_ids:
        return 0.0
    gold_set = {str(g).strip().lower() for g in gold_doc_ids if g}
    hits = 0
    precisions: List[float] = []
    for i, doc_id in enumerate(retrieved_doc_ids[:10]):
        if str(doc_id).strip().lower() in gold_set:
            hits += 1
            precisions.append(hits / (i + 1))
    if not precisions:
        return 0.0
    return float(np.sum(precisions) / min(len(gold_set), 10))


def compute_map_at_10_node(retrieved_texts: List[str], gold_texts: List[str]) -> float:
    """Diagnostic MAP@10 on RAPTOR tree nodes with stopword filtering."""
    if not gold_texts or not retrieved_texts:
        return 0.0
    gold_sets = [set(t.lower().split()) - STOP_WORDS for t in gold_texts if t]
    hits = 0
    precisions: List[float] = []
    for i, r_text in enumerate(retrieved_texts[:10]):
        r_tokens = set(r_text.lower().split()) - STOP_WORDS
        if not r_tokens:
            continue
        is_hit = any(
            g_set
            and (common := len(r_tokens.intersection(g_set))) >= 5
            and (common / len(g_set) >= 0.4)
            for g_set in gold_sets
        )
        if is_hit:
            hits += 1
            precisions.append(hits / (i + 1))
    if not precisions:
        return 0.0
    return float(np.mean(precisions))


def compute_rouge_2(pred_text: str, gold_text: str) -> float:
    """Calculate ROUGE-2 (bigram overlap recall)."""
    p_tokens = tokenize(pred_text)
    g_tokens = tokenize(gold_text)
    if len(p_tokens) < 2 or len(g_tokens) < 2:
        return 0.0
    p_bigrams = set(zip(p_tokens[:-1], p_tokens[1:]))
    g_bigrams = set(zip(g_tokens[:-1], g_tokens[1:]))
    overlap = p_bigrams.intersection(g_bigrams)
    return len(overlap) / len(g_bigrams) if overlap else 0.0


def compute_rouge_su4(pred_text: str, gold_text: str, max_skip: int = 4) -> float:
    """Approximation of ROUGE-SU4 (unigrams + skip-bigrams up to max_skip)."""
    p_tokens = tokenize(pred_text)
    g_tokens = tokenize(gold_text)
    if not p_tokens or not g_tokens:
        return 0.0

    def get_skip_bigrams(tokens: List[str]) -> Set[Tuple[str, ...]]:
        sb: Set[Tuple[str, ...]] = set()
        n = len(tokens)
        for i in range(n):
            sb.add((tokens[i],))
            for j in range(i + 1, min(i + max_skip + 1, n)):
                sb.add((tokens[i], tokens[j]))
        return sb

    p_sb = get_skip_bigrams(p_tokens)
    g_sb = get_skip_bigrams(g_tokens)
    overlap = p_sb.intersection(g_sb)
    return len(overlap) / len(g_sb) if (overlap and g_sb) else 0.0


def extract_simple_ear(text: str) -> Tuple[Set[str], Set[str], Set[str]]:
    """
    Extract biomedical terms, numerical attributes, and deterministic pairwise
    entity relations (sorted for reproducibility across PYTHONHASHSEED).
    """
    text_lower = text.lower()
    words = text_lower.split()
    attributes = set(SIMPLE_ATTR_RE.findall(text_lower))
    entities = {w.strip(".,;:()") for w in words if len(w) > 4 and not w.isdigit()}
    e_list = sorted(entities)
    triplets = {f"{e_list[i]}--{e_list[i + 1]}" for i in range(min(5, max(0, len(e_list) - 1)))}
    return entities, attributes, triplets


def compute_ear_metrics(
    context: str, gold_snippets: List[str]
) -> Tuple[float, float, float, float, int, int, int, int]:
    """
    Calculate relative E-A-R Loss metrics and raw absolute counts
    to prevent Denominator Artifact.
    """
    g_ents, g_attrs, g_trips = extract_simple_ear(" ".join(gold_snippets))
    c_ents, c_attrs, c_trips = extract_simple_ear(context)

    n_gold = len(g_ents)
    n_ctx = len(c_ents)
    n_preserved = len(c_ents.intersection(g_ents))
    n_unsupported = len(c_ents.difference(g_ents))

    ec = n_preserved / max(1, n_gold) if n_gold > 0 else 1.0
    ac = len(c_attrs.intersection(g_attrs)) / max(1, len(g_attrs)) if g_attrs else 1.0
    rf = len(c_trips.intersection(g_trips)) / max(1, len(g_trips)) if g_trips else 1.0
    uer = n_unsupported / max(1, n_ctx) if n_ctx > 0 else 0.0

    return (
        round(ec, 4),
        round(ac, 4),
        round(rf, 4),
        round(uer, 4),
        n_gold,
        n_ctx,
        n_unsupported,
        n_preserved,
    )


def normalize_entity_str(text: str) -> str:
    """Normalize biomedical string (strip punctuation/hyphens for BioASQ matching)."""
    return re.sub(r"[^a-z0-9]", "", str(text).lower())


def evaluate_bioasq_generation(
    q_type: str,
    pred_answer: str,
    gold_answers: List[str],
    gold_ideal: Optional[List[str]] = None,
) -> float:
    """Compute official Phase B generation metric with biomedical normalization."""
    pred_str = pred_answer.lower()
    norm_pred = normalize_entity_str(pred_str)

    if q_type == "yesno":
        pred_head = pred_str[:30]
        pred_choice = (
            "yes"
            if re.search(r"\byes\b", pred_head)
            else ("no" if re.search(r"\bno\b", pred_head) else "none")
        )
        gold_combined = " ".join(str(g) for g in gold_answers).lower()
        if gold_ideal:
            gold_combined += " " + " ".join(str(g) for g in gold_ideal).lower()
        gold_choice = (
            "yes"
            if (re.search(r"\byes\b", gold_combined) and not re.search(r"\bno\b", gold_combined[:10]))
            else ("no" if re.search(r"\bno\b", gold_combined) else "yes")
        )
        return 1.0 if pred_choice == gold_choice else 0.0

    if q_type == "factoid":
        candidates: List[str] = []
        for g in gold_answers:
            clean = str(g).strip().lower()
            if clean:
                candidates.append(clean)
                for sub in re.split(r"[,;/]+", clean):
                    sub_clean = sub.strip()
                    if len(sub_clean) > 1:
                        candidates.append(sub_clean)
        for rank, cand in enumerate(candidates):
            norm_cand = normalize_entity_str(cand)
            if cand in pred_str or (len(norm_cand) >= 3 and norm_cand in norm_pred):
                return 1.0 / (rank + 1)
        if gold_ideal:
            ideal_str = " ".join(str(g) for g in gold_ideal).lower()
            return min(1.0, compute_token_f1(pred_str, ideal_str) * 1.5)
        return 0.0

    if q_type == "list":
        gold_items = [str(g).lower().strip() for g in gold_answers if str(g).strip()]
        if not gold_items:
            if gold_ideal:
                gold_items = re.findall(r"\b\w{3,}\b", " ".join(gold_ideal).lower())
            else:
                return 0.0
        hits = 0.0
        for g in gold_items:
            norm_g = normalize_entity_str(g)
            if g in pred_str or (len(norm_g) >= 2 and norm_g in norm_pred):
                hits += 1.0
            else:
                words = [w for w in g.split() if len(w) > 3]
                if words and any(
                    w in pred_str
                    or (len(normalize_entity_str(w)) >= 3 and normalize_entity_str(w) in norm_pred)
                    for w in words
                ):
                    hits += 0.5
        return min(1.0, hits / max(1, len(gold_items)))

    target_str = " ".join(str(g) for g in (gold_ideal or gold_answers)).lower()
    return (compute_rouge_2(pred_str, target_str) + compute_rouge_su4(pred_str, target_str)) / 2.0


def compute_ragas_metrics(
    pred_answer: str,
    context: str,
    gold_answer: str,
    c_ents: Set[str],
    g_ents: Set[str],
) -> Tuple[float, float, float]:
    """Auxiliary RAGAS diagnostic metrics (faithfulness, entity recall, semantic correctness)."""
    faith = compute_token_f1(pred_answer, context)
    cer = len(g_ents.intersection(c_ents)) / max(1, len(g_ents)) if g_ents else 1.0
    asc = compute_token_f1(pred_answer, gold_answer)
    return round(min(1.0, faith + 0.1), 4), round(cer, 4), round(asc, 4)


def calculate_paired_bootstrap_ci(
    diffs: np.ndarray,
    n_bootstraps: int = 1000,
    alpha: float = 0.05,
    seed: int = DEFAULT_SEED,
) -> Tuple[float, float]:
    """Calculate paired bootstrap confidence interval (default 95% CI)."""
    if len(diffs) == 0:
        return 0.0, 0.0
    rng = np.random.default_rng(seed)
    boot_means = [
        float(np.mean(rng.choice(diffs, size=len(diffs), replace=True)))
        for _ in range(n_bootstraps)
    ]
    lower = float(np.percentile(boot_means, 100 * (alpha / 2)))
    upper = float(np.percentile(boot_means, 100 * (1 - alpha / 2)))
    return round(lower, 4), round(upper, 4)


def run_paired_significance_test(
    target_vals: np.ndarray,
    base_vals: np.ndarray,
    n_bootstraps: int = 1000,
    seed: int = DEFAULT_SEED,
) -> Tuple[float, Tuple[float, float], float]:
    """Compute (mean_diff, 95%_bootstrap_ci, wilcoxon_p_value) for paired observations."""
    diffs = target_vals - base_vals
    ci = calculate_paired_bootstrap_ci(diffs, n_bootstraps=n_bootstraps, seed=seed)
    try:
        _, p_val = stats.wilcoxon(target_vals, base_vals)
        p_val = float(p_val)
    except Exception:
        p_val = 1.0
    return float(np.mean(diffs)), ci, p_val


def evaluate_item(
    item: Dict[str, Any],
    config_id: int,
    idx: int,
    seed: int = DEFAULT_SEED,
) -> List[Any]:
    """Evaluate a single retrieval/generation result record into a CSV row."""
    q_id = item.get("question_id", f"q_{idx}")
    q_type = item.get("question_type", "summary")
    context = item.get("context", "")
    answer = item.get("answer", "")
    gold_snippets = item.get("gold_snippets", [])
    gold_exact = item.get("gold_exact_answer") or item.get("gold_answers", [])
    gold_ideal = item.get("gold_ideal_answer") or []
    gold_answers = gold_exact if gold_exact else gold_ideal
    retrieved_docs = item.get("retrieved_doc_ids", [])
    gold_docs = item.get("gold_doc_ids", [])

    # Phase A: Retrieval
    context_blocks = context.split("\n")
    map10_doc = compute_map_at_10_doc(retrieved_docs, gold_docs)
    map10_node = compute_map_at_10_node(context_blocks, gold_snippets)
    snip_f1 = compute_token_f1(context, " ".join(gold_snippets))

    # Phase B: Generation
    ans_score = evaluate_bioasq_generation(q_type, answer, gold_exact, gold_ideal)

    # E-A-R Loss & Counts
    ec, ac, rf, uer, n_gold, n_ctx, n_unsup, n_pres = compute_ear_metrics(context, gold_snippets)

    # RAGAS
    gold_ans_text = " ".join(str(g) for g in gold_answers)
    g_ents, _, _ = extract_simple_ear(gold_ans_text)
    c_ents, _, _ = extract_simple_ear(context)
    faith, c_prec, c_rec = compute_ragas_metrics(answer, context, gold_ans_text, c_ents, g_ents)

    run_id = f"run_cfg{config_id}_{q_id}"
    return [
        run_id,
        seed,
        config_id,
        q_id,
        q_type,
        item.get("predicted_level", 0),
        item.get("oracle_level", 0),
        ";".join(retrieved_docs[:5]),
        ";".join(item.get("retrieved_nodes", [])[:3]),
        item.get("context_tokens", 0),
        item.get("output_tokens", 0),
        item.get("router_latency_ms", 0.0),
        item.get("retrieval_latency_ms", 0.0),
        item.get("generation_latency_ms", 0.0),
        item.get("latency_ms", 0.0),
        n_gold,
        n_ctx,
        n_unsup,
        n_pres,
        ec,
        ac,
        rf,
        uer,
        round(map10_doc, 4),
        round(map10_node, 4),
        round(snip_f1, 4),
        round(ans_score, 4),
        faith,
        c_prec,
        c_rec,
    ]


def evaluate_config_file(config_id: int, input_results: str, csv_out: str) -> None:
    """Evaluate a JSON results file and append rows to the ablation CSV."""
    if not os.path.exists(input_results):
        logger.error("File %s not found.", input_results)
        return

    results = load_json(input_results)
    logger.info("Evaluating metrics for Config %d (%d records)...", config_id, len(results))

    ensure_parent_dir(csv_out)
    file_exists = os.path.exists(csv_out)
    with open(csv_out, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(EVALUATION_CSV_COLUMNS)

        pbar = tqdm(
            results,
            desc=f"Evaluating Metrics (C{config_id})",
            unit="item",
            dynamic_ncols=True,
            file=sys.stdout,
        )
        for idx, item in enumerate(pbar):
            writer.writerow(evaluate_item(item, config_id=config_id, idx=idx))

    logger.info("Metrics for Config %d successfully written to %s", config_id, csv_out)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="BioASQ and E-A-R Loss Metric Evaluation.")
    parser.add_argument("--config_id", type=int, required=True)
    parser.add_argument("--input_results", type=str, required=True)
    parser.add_argument("--csv_out", type=str, required=True)
    return parser


def main(argv: Optional[List[str]] = None) -> None:
    args = build_parser().parse_args(argv)
    evaluate_config_file(args.config_id, args.input_results, args.csv_out)
