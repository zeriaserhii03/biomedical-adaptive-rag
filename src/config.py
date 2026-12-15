"""
Centralized configuration, constants, and ablation definitions for the
Biomedical Adaptive Granularity RAG pipeline.
"""

from dataclasses import dataclass
from typing import Dict, List
import os


def _load_dotenv(dotenv_path: str = ".env") -> None:
    """Load simple KEY=VALUE pairs from a local .env file without overriding existing env vars."""
    if not os.path.exists(dotenv_path):
        return
    with open(dotenv_path, "r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or "=" not in stripped:
                continue
            key, _, value = stripped.partition("=")
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = value


_load_dotenv()


# Model identifiers
MEDCPT_QUERY_MODEL = "ncbi/MedCPT-Query-Encoder"
MEDCPT_ARTICLE_MODEL = "ncbi/MedCPT-Article-Encoder"
DEFAULT_GROQ_MODEL = os.environ.get("GROQ_MODEL", "qwen/qwen3.8-27b")
DEFAULT_SPACY_MODEL = "en_core_sci_sm"
EMBEDDING_DIM = 768

# Default file paths
DEFAULT_RAW_DATA = "data/BioASQ-training.json"
DEFAULT_SPLITS_DIR = "data/splits"
DEFAULT_TREES_DIR = "data/trees"
DEFAULT_MODELS_DIR = "models"
DEFAULT_PLOTS_DIR = "plots"
DEFAULT_ROUTER_MODEL = "models/router_lgbm.pkl"
DEFAULT_RESULTS_CSV = "results_ablation.csv"

# Utility router hyperparameters
LAMBDA_TOKENS = 0.0001
MU_LATENCY = 0.0001
DEFAULT_SEED = 42

# BioASQ question types
QUESTION_TYPES = ("yesno", "list", "factoid", "summary")


@dataclass(frozen=True)
class AblationConfig:
    """Declarative specification of an experimental ablation configuration."""

    id: int
    name: str
    short_label: str
    tree_type: str  # "standard" or "ep"
    mode_c: bool
    desc: str
    color: str


ABLATION_CONFIGS: List[AblationConfig] = [
    AblationConfig(
        id=0,
        name="Mode C: Gold Context (LLM Ceiling)",
        short_label="C0: Gold Context (Ceiling)",
        tree_type="standard",
        mode_c=True,
        desc="Diagnostic mode: passing reference (Gold) snippets directly into LLM.",
        color="#7F7F7F",
    ),
    AblationConfig(
        id=1,
        name="Flat RAG (Baseline)",
        short_label="C1: Flat RAG (MedCPT)",
        tree_type="standard",
        mode_c=False,
        desc="Dense retrieval MedCPT + FAISS over leaf passages (Leaf level).",
        color="#1F77B4",
    ),
    AblationConfig(
        id=2,
        name="Standard RAPTOR",
        short_label="C2: Standard RAPTOR",
        tree_type="standard",
        mode_c=False,
        desc="RAPTOR without entity preservation, cross-layer retrieval.",
        color="#FF7F0E",
    ),
    AblationConfig(
        id=3,
        name="RAPTOR + Entity Preservation (EP)",
        short_label="C3: RAPTOR + EP",
        tree_type="ep",
        mode_c=False,
        desc="RAPTOR with mandatory E-A-R triplet preservation during summarization.",
        color="#2CA02C",
    ),
    AblationConfig(
        id=4,
        name="RAPTOR + Adaptive Router",
        short_label="C4: RAPTOR + Adaptive Router",
        tree_type="standard",
        mode_c=False,
        desc="RAPTOR with granularity level selection via LightGBM classifier.",
        color="#9467BD",
    ),
    AblationConfig(
        id=5,
        name="RAPTOR + Static Heuristic Router",
        short_label="C5: Static Heuristic Router",
        tree_type="standard",
        mode_c=False,
        desc="RAPTOR with static heuristic / utility-guided level routing.",
        color="#8C564B",
    ),
    AblationConfig(
        id=6,
        name="Combined System (Final Proposed Method)",
        short_label="C6: Combined (EP + Router)",
        tree_type="ep",
        mode_c=False,
        desc="RAPTOR + Entity Preservation + Adaptive Granularity Routing.",
        color="#D62728",
    ),
]

CONFIG_BY_ID: Dict[int, AblationConfig] = {cfg.id: cfg for cfg in ABLATION_CONFIGS}
CONFIG_LABELS: Dict[int, str] = {cfg.id: cfg.short_label for cfg in ABLATION_CONFIGS}
CONFIG_COLORS: Dict[int, str] = {cfg.id: cfg.color for cfg in ABLATION_CONFIGS}

EVALUATION_CSV_COLUMNS: List[str] = [
    "run_id",
    "seed",
    "config_id",
    "question_id",
    "question_type",
    "predicted_level",
    "oracle_level",
    "retrieved_doc_ids",
    "retrieved_snippet_ids",
    "context_tokens",
    "output_tokens",
    "router_latency_ms",
    "retrieval_latency_ms",
    "generation_latency_ms",
    "latency_ms",
    "n_gold_entities",
    "n_context_entities",
    "n_unsupported_entities",
    "n_preserved_entities",
    "entity_coverage",
    "attribute_coverage",
    "relation_fidelity",
    "unsupported_entity_rate",
    "map_at_10_doc",
    "map_at_10_node",
    "snippet_f1",
    "answer_f1_rouge",
    "ragas_faithfulness",
    "ragas_context_entity_recall",
    "ragas_answer_semantic_correctness",
]
