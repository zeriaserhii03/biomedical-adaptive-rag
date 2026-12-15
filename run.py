#!/usr/bin/env python3
"""
Unified CLI entry point for the Biomedical Adaptive Granularity RAG pipeline.

Usage:
    python run.py <command> [options]

Commands:
    load      Load and split BioASQ dataset into train/dev/test
    ear       Extract biomedical E-A-R (Entities, Attributes, Relations)
    trees     Build hierarchical RAPTOR trees (Standard / Entity-Preserving)
    router    Train LightGBM granularity router on Oracle utility labels
    retrieve  Run MedCPT + FAISS dense retrieval and Groq answer generation
    eval      Evaluate BioASQ Phase A/B, E-A-R Loss, and RAGAS metrics
    viz       Generate publication figures, LaTeX/Markdown tables, and significance report
    all       Run full end-to-end ablation study across configurations C0-C6
"""

import importlib
import sys
from typing import Dict, Tuple

COMMANDS: Dict[str, Tuple[str, str]] = {
    "load": ("src.data_loader", "Load and split BioASQ dataset"),
    "ear": ("src.ear_extractor", "Extract biomedical E-A-R invariants"),
    "trees": ("src.raptor_builder", "Build RAPTOR trees (Standard / EP)"),
    "router": ("src.router", "Train LightGBM granularity router"),
    "retrieve": ("src.retrieval", "Run MedCPT+FAISS retrieval and LLM generation"),
    "eval": ("src.evaluation", "Compute BioASQ, E-A-R, and RAGAS metrics"),
    "viz": ("src.visualization", "Generate plots and academic reports"),
    "all": ("src.orchestrator", "Run full end-to-end ablation study (C0-C6)"),
}


def print_usage() -> None:
    print("Usage: python run.py <command> [command-options]\n")
    print("Available commands:")
    for cmd, (_, desc) in COMMANDS.items():
        print(f"  {cmd:<10} {desc}")
    print("\nRun `python run.py <command> --help` for command-specific options.")


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help", "help"):
        print_usage()
        sys.exit(0)

    cmd = sys.argv[1]
    if cmd not in COMMANDS:
        print(f"[run.py] Unknown command: '{cmd}'\n", file=sys.stderr)
        print_usage()
        sys.exit(2)

    module_path, _ = COMMANDS[cmd]
    module = importlib.import_module(module_path)
    module.main(sys.argv[2:])


if __name__ == "__main__":
    main()
