# Adaptive Granularity RAG with RAPTOR & E-A-R Preservation

Code and reproduction scripts for the paper:
**"Hierarchical Retrieval-Augmented Generation with E-A-R Triplet Preservation and Adaptive Granularity Routing in Biomedical Question Answering"**.

## Overview

Flat RAG struggles on multi-document biomedical QA when evidence is scattered across separate PubMed abstracts. Hierarchical tree indexing (RAPTOR) addresses context aggregation through recursive clustering and summarization, but introduces two practical issues in clinical text:

1. **Invariant loss during summarization:** recursive compression drops specific biomedical entities, numerical values (dosages, percentages, $p$-values, confidence intervals), and directed relations, increasing the unsupported entity rate (UER) to 20.0%.
2. **Fixed retrieval granularity:** point queries (*factoid*, *yes/no*) work best on raw leaf passages ($L_0$), while broad queries (*summary*) benefit from upper-level syntheses ($L_2$). Searching all layers at once adds noise and latency.

This repository implements two additions on top of RAPTOR (Configuration C6):
- **E-A-R invariant preservation:** extracts biomedical entities, numerical attributes, and dependency-parsed relations from source snippets and constrains upper-layer summarization ($L_1$, $L_2$) to retain them.
- **Granularity router:** a LightGBM classifier trained on Oracle utility labels that routes each query to a single tree layer ($L_0$, $L_1$, or $L_2$) in ~14 ms before MedCPT + FAISS retrieval.

```mermaid
flowchart TD
    Q["Biomedical Question (BioASQ)"] --> Router["Granularity Router (LightGBM)"]

    subgraph RAPTOR["RAPTOR Tree with E-A-R Preservation"]
        L0["Level 0: Leaf Snippets"]
        L1["Level 1: Cluster Summaries"]
        L2["Level 2: Root Synthesis"]
        L0 -.->|"E-A-R Triplets and Attributes"| L1
        L1 -.->|"Preserve Invariants"| L2
    end

    Router -->|"Factoid / Yes-No"| L0
    Router -->|"List / Local Cluster"| L1
    Router -->|"Summary"| L2

    L0 --> Ret["Dense Retrieval (MedCPT + FAISS)"]
    L1 --> Ret
    L2 --> Ret

    Ret --> TopK["Top-K Context"]
    TopK --> LLM["LLM Generator (Groq API)"]
    LLM --> Answer["Answer"]
```

## Results (BioASQ 11b)

Evaluation across 7 ablation configurations (280 runs total) on a stratified BioASQ 11b split:

| Configuration | MAP@10 (Doc) | Snippet F1 | Answer F1/ROUGE | Entity Coverage | Attribute Coverage | Relation Fidelity | UER ↓ | Alg. Latency | Total Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| C0: Gold Context (Oracle) | 1.0000 | 0.4573 | 0.6860 | 1.0000 | 1.0000 | 0.8400 | 0.1068 | 0.5 ms | 6440.2 ms |
| C1: Flat RAG (MedCPT) | 0.6186 | 0.3273 | 0.5752 | 0.5053 | 0.5197 | 0.2300 | 0.1097 | 89.4 ms | 581.9 ms |
| C2: Standard RAPTOR | 0.6387 | 0.2591 | 0.6194 | 0.5054 | 0.5161 | 0.1200 | 0.2002 | 62.6 ms | 527.7 ms |
| C3: RAPTOR + EP | 0.6706 | 0.2426 | 0.6062 | 0.5640 | 0.5206 | 0.1950 | 0.2042 | 63.1 ms | 646.4 ms |
| C4: RAPTOR + Adaptive Router | 0.7705 | 0.3444 | 0.6209 | 0.5440 | 0.5777 | 0.2300 | 0.1632 | 86.5 ms | 500.7 ms |
| C5: Static Heuristic Router | 0.7205 | 0.3398 | 0.4894 | 0.5448 | 0.5913 | 0.2750 | 0.1527 | 76.5 ms | 604.4 ms |
| **C6: Combined (EP + Router)** | **0.7705** | **0.3444** | **0.6510** | **0.6406** | **0.6056** | **0.2900** | **0.1211** | 92.3 ms | 1015.1 ms |

Summary of main comparisons (C6 vs C2):
- **UER:** reduced from 20.02% to 12.11% ($\Delta = -7.91\%$, 95% bootstrap CI $[-11.11\%, -4.55\%]$, Wilcoxon $p = 1.76 \times 10^{-4}$).
- **MAP@10:** increased from 0.6387 to 0.7705 ($p = 3.47 \times 10^{-3}$).
- **Entity Coverage:** increased from 0.5053 (C1) to 0.6406 (C6).
- **By question type (C6):** *factoid* 0.6189 F1 (Oracle: 0.6182), *yes/no* 1.0000 accuracy, *summary* 0.8891 MedCPT cosine similarity against gold references.
- **Router overhead:** 14.2 ms mean latency (~1.4% of total pipeline time).

## Figures

Multi-metric comparison across retrieval, invariant retention, reliability, and efficiency:

<p align="center">
  <img src="plots/rag_tradeoff_radar_chart.png" width="80%" alt="RAG Trade-off Radar Chart"/>
</p>

MAP@10 and Entity Coverage vs retrieval/routing latency:

<p align="center">
  <img src="plots/pareto_frontier_map_vs_latency.png" width="95%" alt="Pareto Frontier"/>
</p>

End-to-end and algorithmic latency breakdown:

<p align="center">
  <img src="plots/latency_breakdown.png" width="95%" alt="Latency Breakdown"/>
</p>

## Project Layout

```text
├── run.py                 # CLI entry point (`python run.py <command>`)
├── src/
│   ├── config.py          # Constants, paths, and C0–C6 configuration definitions
│   ├── utils.py           # Logging, JSON I/O, PMID parsing, memory cleanup
│   ├── data_loader.py     # BioASQ question-level train/dev/test splitting
│   ├── ear_extractor.py   # scispaCy NER, numerical attribute & dependency triplet extraction
│   ├── embeddings.py      # NCBI MedCPT query/article encoder wrapper
│   ├── raptor_builder.py  # GMM/K-Means clustering & recursive tree summarization
│   ├── router.py          # Utility scoring and LightGBM granularity router
│   ├── retrieval.py       # FAISS IndexFlatIP retrieval & Groq generation
│   ├── evaluation.py      # BioASQ Phase A/B, E-A-R, RAGAS, and significance tests
│   ├── visualization.py   # Figures (PNG/PDF/SVG) and Markdown/LaTeX tables
│   └── orchestrator.py    # End-to-end C0–C6 ablation runner
├── tests/                 # Unit tests (`unittest`)
├── data/                  # BioASQ splits, prebuilt trees, and per-config outputs
├── models/                # Pre-trained router (`router_lgbm.pkl`)
├── plots/                 # Generated figures and tables
├── reproduce.sh           # Reproduction wrapper (`--eval` / `--full`)
├── pyproject.toml         # Static analysis config
├── requirements.txt
└── .env.example
```

## Setup

Python 3.10+ is required.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

For full pipeline runs that call the Groq API, create `.env` from the template and set `GROQ_API_KEY`:

```bash
cp .env.example .env
```

## Usage

### Re-run evaluation and plots (no GPU or API key needed)

Uses the precomputed outputs in `data/results_config_*.json` and finishes in a few seconds:

```bash
./reproduce.sh --eval
```

Outputs are written to `results_ablation.csv` and `plots/` (figures in PNG/PDF/SVG, `ablation_summary_table.md`, `ablation_table.tex`, and `statistical_significance_report.md`).

### Full pipeline from scratch

```bash
./reproduce.sh --full
```

Individual stages can also be run via `run.py`:

```bash
python run.py load                                           # Split dataset
python run.py ear                                            # Extract E-A-R annotations
python run.py trees --build_both                             # Build Standard & EP RAPTOR trees
python run.py router                                         # Train LightGBM router
python run.py all                                            # Run full C0–C6 ablation
python run.py eval --config_id 6 --input_results data/results_config_6.json --csv_out results_ablation.csv
python run.py viz --csv_file results_ablation.csv --out_dir plots
```

### Tests

```bash
python -m unittest discover -s tests -v
```

## License

MIT License. See [LICENSE](LICENSE).
