#!/bin/bash
# ─────────────────────────────────────────────────────────────────────────────
# PDF Similarity Detector — Runner Script
# ─────────────────────────────────────────────────────────────────────────────
# Usage:
#   ./run.sh /path/to/pdf-folder
#   ./run.sh /path/to/pdf-folder 0.7
#   ./run.sh /path/to/pdf-folder 0.7 results.csv
# ─────────────────────────────────────────────────────────────────────────────

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
VENV_DIR="$SCRIPT_DIR/.venv"
PYTHON_SCRIPT="$SCRIPT_DIR/pdf_similarity.py"
REQUIREMENTS="$SCRIPT_DIR/requirements.txt"

# ─── Arguments ────────────────────────────────────────────────────────────────
PDF_PATH="${1:-}"
THRESHOLD="${2:-0.5}"
OUTPUT="${3:-}"

if [ -z "$PDF_PATH" ]; then
  echo "❌ Usage: ./run.sh <pdf-folder> [threshold] [output.csv]"
  echo ""
  echo "  Examples:"
  echo "    ./run.sh ./submissions"
  echo "    ./run.sh ./submissions 0.7"
  echo "    ./run.sh ./submissions 0.7 results.csv"
  exit 1
fi

# ─── Setup Virtual Environment (first run only) ──────────────────────────────
if [ ! -d "$VENV_DIR" ]; then
  echo "🔧 Creating virtual environment..."
  python3 -m venv "$VENV_DIR"
  echo "📦 Installing dependencies..."
  "$VENV_DIR/bin/pip" install --upgrade pip -q
  "$VENV_DIR/bin/pip" install -r "$REQUIREMENTS" -q
  echo "✅ Setup complete!"
  echo ""
fi

# ─── Run Similarity ───────────────────────────────────────────────────────────
CLUSTER_SCRIPT="$SCRIPT_DIR/cluster_results.py"

if [ -n "$OUTPUT" ]; then
  "$VENV_DIR/bin/python" "$PYTHON_SCRIPT" --path "$PDF_PATH" --threshold "$THRESHOLD" --output "$OUTPUT"
  SIMILARITY_EXIT=$?
else
  # Auto-generate output name from folder name
  FOLDER_NAME=$(basename "$PDF_PATH")
  OUTPUT="${FOLDER_NAME}.csv"
  "$VENV_DIR/bin/python" "$PYTHON_SCRIPT" --path "$PDF_PATH" --threshold "$THRESHOLD" --output "$OUTPUT"
  SIMILARITY_EXIT=$?
fi

# ─── Run Clustering (after similarity completes) ─────────────────────────────
if [ $SIMILARITY_EXIT -eq 0 ] && [ -f "$OUTPUT" ]; then
  # Generate cluster filenames: results.csv → results_cluster.csv + results_cluster.html
  CLUSTER_OUTPUT="${OUTPUT%.csv}_cluster.csv"
  CLUSTER_HTML="${OUTPUT%.csv}_cluster.html"

  echo ""
  echo "─────────────────────────────────────────────────────────────────"
  echo "📊 Running clustering on: $OUTPUT"
  echo "─────────────────────────────────────────────────────────────────"

  # Export CSV cluster
  "$VENV_DIR/bin/python" "$CLUSTER_SCRIPT" --input "$OUTPUT" --output "$CLUSTER_OUTPUT" --pdf-path "$PDF_PATH"

  # Export HTML cluster (with clickable PDF links)
  "$VENV_DIR/bin/python" "$CLUSTER_SCRIPT" --input "$OUTPUT" --output "$CLUSTER_HTML" --pdf-path "$PDF_PATH"

  echo ""
  echo "✅ Done! Output files:"
  echo "   📄 Similarity: $OUTPUT"
  echo "   📄 Cluster CSV: $CLUSTER_OUTPUT"
  echo "   🌐 Cluster HTML: $CLUSTER_HTML (buka di browser untuk klik PDF)"
else
  echo "⚠️  Similarity step failed or no output file generated. Skipping clustering."
  exit ${SIMILARITY_EXIT:-1}
fi
