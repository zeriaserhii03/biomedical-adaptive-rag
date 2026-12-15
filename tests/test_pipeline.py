"""Unit and integration tests for the src package."""

import importlib.util
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT_DIR = str(Path(__file__).resolve().parent.parent)
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import numpy as np

from src.config import ABLATION_CONFIGS, CONFIG_BY_ID, CONFIG_COLORS, CONFIG_LABELS
from src.data_loader import load_dataset, save_splits, split_dataset
from src.evaluation import (
    calculate_paired_bootstrap_ci,
    compute_ear_metrics,
    compute_map_at_10_doc,
    compute_map_at_10_node,
    compute_rouge_2,
    compute_rouge_su4,
    compute_token_f1,
    evaluate_bioasq_generation,
    extract_simple_ear,
    run_paired_significance_test,
)
from src.utils import (
    ensure_parent_dir,
    extract_pmid,
    flatten_exact_answer,
    load_json,
    save_json,
)


def _has_pkgs(*names: str) -> bool:
    return all(importlib.util.find_spec(n) is not None for n in names)


class TestConfigAndUtils(unittest.TestCase):
    def test_ablation_configs_consistent(self):
        self.assertEqual(len(ABLATION_CONFIGS), 7)
        self.assertEqual(set(CONFIG_BY_ID.keys()), {0, 1, 2, 3, 4, 5, 6})
        self.assertEqual(set(CONFIG_LABELS.keys()), set(CONFIG_COLORS.keys()))

    def test_extract_pmid(self):
        self.assertEqual(extract_pmid("http://www.ncbi.nlm.nih.gov/pubmed/12345678/"), "12345678")
        self.assertEqual(extract_pmid("987654"), "987654")

    def test_flatten_exact_answer(self):
        self.assertEqual(flatten_exact_answer([["TP53", "BRCA1"], "EGFR"]), ["TP53", "BRCA1", "EGFR"])
        self.assertEqual(flatten_exact_answer("yes"), ["yes"])
        self.assertEqual(flatten_exact_answer(None), [])

    def test_save_and_load_json_bare_filename(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            orig = os.getcwd()
            try:
                os.chdir(tmpdir)
                ensure_parent_dir("bare.json")
                save_json({"ok": True}, "bare.json")
                self.assertEqual(load_json("bare.json"), {"ok": True})
            finally:
                os.chdir(orig)


class TestDataLoader(unittest.TestCase):
    def test_split_dataset_disjoint_and_deterministic(self):
        questions = [{"id": f"q{i}", "body": f"Question {i}?"} for i in range(20)]
        tr1, dv1, ts1 = split_dataset(questions, seed=42)
        tr2, dv2, ts2 = split_dataset(questions, seed=42)

        self.assertEqual([q["id"] for q in tr1], [q["id"] for q in tr2])
        self.assertEqual(len(tr1) + len(dv1) + len(ts1), 20)

        ids_tr = {q["id"] for q in tr1}
        ids_dv = {q["id"] for q in dv1}
        ids_ts = {q["id"] for q in ts1}
        self.assertTrue(ids_tr.isdisjoint(ids_dv))
        self.assertTrue(ids_tr.isdisjoint(ids_ts))
        self.assertTrue(ids_dv.isdisjoint(ids_ts))

    def test_split_dataset_invalid_ratios(self):
        questions = [{"id": f"q{i}"} for i in range(5)]
        with self.assertRaises(ValueError):
            split_dataset(questions, train_ratio=0.5, dev_ratio=0.5, test_ratio=0.5)

    def test_save_and_load_splits(self):
        questions = [{"id": f"q{i}"} for i in range(10)]
        tr, dv, ts = split_dataset(questions, seed=7)
        with tempfile.TemporaryDirectory() as tmpdir:
            save_splits(tr, dv, ts, tmpdir)
            loaded = load_dataset(os.path.join(tmpdir, "test.json"))
            self.assertEqual(len(loaded), len(ts))


class TestEvaluation(unittest.TestCase):
    def test_retrieval_and_generation_metrics(self):
        self.assertAlmostEqual(
            compute_map_at_10_doc(["1", "2", "3"], ["1", "3"]), (1.0 + 2.0 / 3.0) / 2.0
        )
        self.assertGreater(
            compute_map_at_10_node(
                ["metformin significantly reduces fasting plasma glucose levels in diabetic patients"],
                ["metformin reduces fasting plasma glucose levels in diabetic patients"],
            ),
            0.9,
        )
        self.assertAlmostEqual(compute_token_f1("tp53 gene mutation", "tp53 gene mutation"), 1.0)
        self.assertGreater(compute_rouge_2("a b c d", "a b c d"), 0.99)
        self.assertGreater(compute_rouge_su4("a b c d", "a b c d"), 0.99)
        self.assertEqual(evaluate_bioasq_generation("yesno", "Yes, confirmed.", ["yes"]), 1.0)
        self.assertEqual(evaluate_bioasq_generation("factoid", "TP53", ["TP53"]), 1.0)
        self.assertEqual(evaluate_bioasq_generation("list", "TP53 and BRCA1", ["TP53", "BRCA1"]), 1.0)

    def test_yesno_word_boundary(self):
        # "known" and "normal" contain "no" as a substring, must not trigger "no"
        self.assertEqual(
            evaluate_bioasq_generation("yesno", "It is known to be normal.", ["no"]),
            0.0,
        )
        self.assertEqual(
            evaluate_bioasq_generation("yesno", "No, there is no effect.", ["no"]),
            1.0,
        )

    def test_extract_simple_ear_deterministic(self):
        text = "Metformin 500 mg lowered glucose levels significantly across diabetic patients."
        self.assertEqual(extract_simple_ear(text), extract_simple_ear(text))

    def test_compute_ear_metrics(self):
        ec, ac, rf, uer, n_g, n_c, n_u, n_p = compute_ear_metrics(
            "Metformin 500 mg lowers glucose in diabetic patients",
            ["Metformin 500 mg lowers glucose in diabetic patients"],
        )
        self.assertEqual(ec, 1.0)
        self.assertEqual(ac, 1.0)
        self.assertEqual(rf, 1.0)
        self.assertEqual(uer, 0.0)
        self.assertEqual(n_u, 0)
        self.assertEqual(n_g, n_p)
        self.assertEqual(n_c, n_g)

    def test_bootstrap_and_significance(self):
        diffs = np.array([0.1, 0.2, 0.15, 0.3, 0.25, 0.18])
        lo, hi = calculate_paired_bootstrap_ci(diffs)
        self.assertLess(lo, hi)
        mean_d, ci, p_val = run_paired_significance_test(diffs, np.zeros_like(diffs))
        self.assertGreater(mean_d, 0.0)
        self.assertLess(ci[0], ci[1])
        self.assertLess(p_val, 0.05)


@unittest.skipUnless(_has_pkgs("spacy"), "spacy not installed in this environment")
class TestEARExtractor(unittest.TestCase):
    def test_extract_attributes(self):
        from src.ear_extractor import extract_attributes

        text = "Metformin 500 mg reduced HbA1c by 1.5% (p < 0.001, 95% CI [1.1, 1.9])."
        attrs = extract_attributes(text)
        types = {a["type"] for a in attrs}
        self.assertIn("dosage_unit", types)
        self.assertIn("percentage", types)
        self.assertIn("statistical", types)

    def test_link_attributes_links_nearest_duplicate_entity_only(self):
        from src.ear_extractor import link_attributes_to_entities

        entities = [
            {"text": "Metformin", "start": 0, "end": 9, "label": "DRUG"},
            {"text": "Metformin", "start": 100, "end": 109, "label": "DRUG"},
        ]
        attrs = [{"text": "500 mg", "type": "dosage_unit", "start": 10, "end": 16}]
        linked_ents, linked_attrs = link_attributes_to_entities(entities, attrs)
        self.assertEqual(linked_ents[0]["attributes"], ["500 mg"])
        self.assertEqual(linked_ents[1]["attributes"], [])
        self.assertEqual(linked_attrs[0]["associated_entity"], "Metformin")


@unittest.skipUnless(_has_pkgs("lightgbm"), "lightgbm not installed in this environment")
class TestRouter(unittest.TestCase):
    def test_feature_extractor_and_utility_with_nested_exact_answer(self):
        from src.router import FeatureExtractor, UtilityCalculator

        q = {
            "id": "q_1",
            "type": "factoid",
            "body": "Which gene shows 20% higher mutation rate?",
            "exact_answer": [["TP53"]],
            "snippets": [{"text": "TP53 shows 20% higher mutation rate."}],
            "query_ear": {"entities": [{"text": "TP53"}]},
            "raptor_tree": {"level_0": [{"node_id": "L0_0", "text": "TP53 shows 20% mutation rate."}]},
        }
        feats = FeatureExtractor.extract_features(q)
        self.assertEqual(len(feats), 10)
        util, rec, tok, _ = UtilityCalculator.compute_layer_utility(q, 0)
        self.assertGreater(rec, 0.9)
        self.assertGreater(tok, 0)
        self.assertGreater(util, 0.0)


@unittest.skipUnless(
    _has_pkgs("pandas", "matplotlib", "seaborn"),
    "visualization dependencies not installed in this environment",
)
class TestVisualization(unittest.TestCase):
    def test_compute_pareto_frontier(self):
        from src.visualization import compute_pareto_frontier

        xs = [89.4, 62.6, 63.1, 86.5, 76.5, 92.3]
        ys = [0.6186, 0.6387, 0.6706, 0.7705, 0.7205, 0.7705]
        fx, fy = compute_pareto_frontier(xs, ys)
        self.assertEqual(fx, [62.6, 63.1, 76.5, 86.5, 92.3])
        self.assertEqual(fy, [0.6387, 0.6706, 0.7205, 0.7705, 0.7705])
        self.assertNotIn(89.4, fx)


if __name__ == "__main__":
    unittest.main()
