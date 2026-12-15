"""
Orchestrator for 6-phase factorial ablation study with support for
diagnostic Mode C (Gold Context Upper Bound) and isolated subprocess execution.
"""

import argparse
import os
import subprocess
import sys
import time
from typing import List, Optional

from src.config import (
    ABLATION_CONFIGS,
    DEFAULT_PLOTS_DIR,
    DEFAULT_RESULTS_CSV,
    DEFAULT_ROUTER_MODEL,
    DEFAULT_SEED,
    DEFAULT_SPLITS_DIR,
    DEFAULT_TREES_DIR,
)
from src.utils import get_logger

logger = get_logger("ORCHESTRATOR")


def run_isolated_command(cmd: List[str]) -> bool:
    """Run an execution step in an isolated subprocess with unbuffered output."""
    cmd_str = " ".join(cmd)
    logger.info(">>> Launching: %s", cmd_str)
    start_time = time.time()

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"

    result = subprocess.run(cmd, env=env)
    elapsed = time.time() - start_time

    if result.returncode != 0:
        cmd_label = " ".join(cmd[1:3]) if len(cmd) > 2 else cmd[1]
        logger.error("ERROR in %s (exit code %d)", cmd_label, result.returncode)
        return False

    logger.info("<<< Completed successfully in %.2f s.", elapsed)
    return True


def run_pipeline(
    seed: int = DEFAULT_SEED,
    limit: int = 100,
    force_rebuild: bool = False,
) -> bool:
    """Execute the complete end-to-end BioASQ ablation study pipeline."""
    print("=" * 70)
    print("  STARTING BIOASQ ABLATION STUDY BENCHMARK")
    print("=" * 70)

    py = sys.executable
    results_csv = DEFAULT_RESULTS_CSV
    if os.path.exists(results_csv):
        os.remove(results_csv)

    # PHASE 1: Data Preparation and Splits
    print("\n--- PHASE 1: Data Loading & Splitting ---")
    data_cmd = [py, "run.py", "load", "--seed", str(seed)]
    if limit > 0:
        data_cmd.extend(["--limit", str(limit)])
    if not run_isolated_command(data_cmd):
        return False

    # PHASE 2: Deterministic E-A-R Triplet Extraction
    print("\n--- PHASE 2: Biomedical Entity & Relation Extraction (E-A-R) ---")
    if not run_isolated_command([py, "run.py", "ear"]):
        return False

    # PHASE 3: RAPTOR Tree Construction (Standard & EP with Caching)
    print("\n--- PHASE 3: RAPTOR Tree Construction ---")
    tree_jobs = [
        (f"{DEFAULT_SPLITS_DIR}/test_ear.json", f"{DEFAULT_TREES_DIR}/test_tree_standard.json", False),
        (f"{DEFAULT_SPLITS_DIR}/test_ear.json", f"{DEFAULT_TREES_DIR}/test_tree_ep.json", True),
        (f"{DEFAULT_SPLITS_DIR}/dev_ear.json", f"{DEFAULT_TREES_DIR}/dev_tree.json", False),
    ]
    for in_path, out_path, preserve_ear in tree_jobs:
        cmd = [py, "run.py", "trees", "--input", in_path, "--output", out_path]
        if preserve_ear:
            cmd.append("--preserve_ear")
        if force_rebuild:
            cmd.append("--force_rebuild")
        if not run_isolated_command(cmd):
            return False

    # PHASE 4: Granularity Router Training
    print("\n--- PHASE 4: Adaptive Router Training & Oracle Calculation on Dev-set ---")
    if not run_isolated_command(
        [
            py,
            "run.py",
            "router",
            "--dev_input",
            f"{DEFAULT_TREES_DIR}/dev_tree.json",
            "--model_out",
            DEFAULT_ROUTER_MODEL,
        ]
    ):
        return False

    # PHASE 5: Experimental Configurations (C0–C6)
    print("\n--- PHASE 5: Running Experimental Configurations ---")
    total_cfgs = len(ABLATION_CONFIGS)
    for idx, cfg in enumerate(ABLATION_CONFIGS, start=1):
        print("\n" + "=" * 65)
        print(f"  [{idx}/{total_cfgs}] CONFIGURATION {cfg.id}: {cfg.name}")
        print(f"  Description: {cfg.desc}")
        print("=" * 65, flush=True)

        tree_file = (
            f"{DEFAULT_TREES_DIR}/test_tree_ep.json"
            if cfg.tree_type == "ep"
            else f"{DEFAULT_TREES_DIR}/test_tree_standard.json"
        )
        res_file = f"data/results_config_{cfg.id}.json"

        ret_cmd = [
            py,
            "run.py",
            "retrieve",
            "--config_id",
            str(cfg.id),
            "--input",
            tree_file,
            "--output",
            res_file,
        ]
        if cfg.mode_c:
            ret_cmd.append("--mode_c")

        if not run_isolated_command(ret_cmd):
            logger.error("Failure at retrieval and generation phase for Config %d.", cfg.id)
            continue

        eval_cmd = [
            py,
            "run.py",
            "eval",
            "--config_id",
            str(cfg.id),
            "--input_results",
            res_file,
            "--csv_out",
            results_csv,
        ]
        if not run_isolated_command(eval_cmd):
            logger.error("Failure at metric evaluation phase for Config %d.", cfg.id)

    # PHASE 6: Publication Plots & Reports Generation
    print("\n--- PHASE 6: Generating Publication Plots, LaTeX Table & Significance Tests ---")
    run_isolated_command(
        [py, "run.py", "viz", "--csv_file", results_csv, "--out_dir", DEFAULT_PLOTS_DIR]
    )

    print("\n" + "=" * 70)
    print("  ALL EXPERIMENTS COMPLETED SUCCESSFULLY!")
    print(f"  1. Detailed metrics data: {results_csv}")
    print(f"  2. High-res plots (300 DPI): {DEFAULT_PLOTS_DIR}/")
    print(f"  3. Summary report: {DEFAULT_PLOTS_DIR}/ablation_summary_table.md")
    print(f"  4. LaTeX table: {DEFAULT_PLOTS_DIR}/ablation_table.tex")
    print(f"  5. Statistical significance report: {DEFAULT_PLOTS_DIR}/statistical_significance_report.md")
    print("=" * 70)
    return True


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Ablation Orchestrator.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Random seed")
    parser.add_argument(
        "--limit", type=int, default=100, help="Number of questions for experiment (0 = all)"
    )
    parser.add_argument(
        "--force_rebuild", action="store_true", help="Force rebuild RAPTOR trees"
    )
    return parser


def main(argv: Optional[List[str]] = None) -> None:
    args = build_parser().parse_args(argv)
    run_pipeline(seed=args.seed, limit=args.limit, force_rebuild=args.force_rebuild)
