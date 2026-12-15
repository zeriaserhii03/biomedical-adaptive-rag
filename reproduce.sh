#!/usr/bin/env bash
# ==============================================================================
# Master Reproduction Script for Biomedical Adaptive Granularity RAG Benchmark
# ==============================================================================
set -e

# Detect python interpreter (respect active env, then project .venv, then system python3/python)
if [ -n "$VIRTUAL_ENV" ] && [ -f "$VIRTUAL_ENV/bin/python" ]; then
    PYTHON="$VIRTUAL_ENV/bin/python"
elif [ -f ".venv/bin/python" ]; then
    PYTHON=".venv/bin/python"
elif command -v python3 &>/dev/null; then
    PYTHON="python3"
elif command -v python &>/dev/null; then
    PYTHON="python"
else
    echo "[-] Error: Python interpreter not found. Please install Python 3.10+."
    exit 1
fi

print_header() {
    echo ""
    echo "================================================================================"
    echo " $1"
    echo "================================================================================"
}

show_help() {
    echo "Usage: ./reproduce.sh [OPTION]"
    echo ""
    echo "Options:"
    echo "  --eval      (Default) Fast statistical evaluation & visualization from precomputed"
    echo "              ablation results (run.py eval + run.py viz)."
    echo "              Takes < 5 seconds. Requires no GPU and no API keys."
    echo ""
    echo "  --full      End-to-end reproduction from scratch (run.py all)."
    echo "              Requires GROQ_API_KEY in .env, PyTorch, and MedCPT encoders."
    echo ""
    echo "  --help      Show this help message."
    echo ""
}

run_eval() {
    print_header "Stage 1/2: Quantitative Metric Evaluation (run.py eval)"
    rm -f results_ablation.csv
    for cfg in {0..6}; do
        if [ -f "data/results_config_${cfg}.json" ]; then
            $PYTHON run.py eval \
                --config_id "$cfg" \
                --input_results "data/results_config_${cfg}.json" \
                --csv_out "results_ablation.csv"
        else
            echo "[-] Warning: data/results_config_${cfg}.json not found."
        fi
    done

    print_header "Stage 2/2: Publication Figures & Academic Reports (run.py viz)"
    $PYTHON run.py viz --csv_file results_ablation.csv --out_dir plots

    print_header "Evaluation & Visualization Complete!"
    echo "[+] All publication figures (PNG, PDF, SVG) and tables are saved in 'plots/'."
    echo "[+] Summary table:               plots/ablation_summary_table.md"
    echo "[+] Statistical test report:     plots/statistical_significance_report.md"
    echo "[+] LaTeX table:                 plots/ablation_table.tex"
}

run_full() {
    if [ ! -f ".env" ]; then
        if [ -z "$GROQ_API_KEY" ]; then
            echo "[-] Error: Neither .env file nor GROQ_API_KEY environment variable found."
            echo "    Please copy .env.example to .env and configure your GROQ_API_KEY:"
            echo "    cp .env.example .env"
            exit 1
        fi
    fi

    print_header "Running Full End-to-End Ablation Pipeline (run.py all)"
    $PYTHON run.py all

    print_header "Full Pipeline Execution Successfully Completed!"
}

# Argument dispatch
MODE="${1:---eval}"

case "$MODE" in
    --eval)
        run_eval
        ;;
    --full)
        run_full
        ;;
    --help|-h)
        show_help
        ;;
    *)
        echo "[-] Unknown option: $MODE"
        show_help
        exit 1
        ;;
esac
