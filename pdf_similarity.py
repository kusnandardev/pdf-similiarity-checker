#!/usr/bin/env python3
"""
PDF Similarity Detector — Production-Grade CLI Tool
====================================================
Detects text similarity among PDF files in a directory using TF-IDF vectorization
and cosine similarity with multiprocessing for optimal performance.

Author: Auto-generated
Usage:
    python pdf_similarity.py --path ./submissions --threshold 0.7 --output results.csv
"""

import argparse
import csv
import logging
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Optional

import fitz  # PyMuPDF — fastest PDF text extraction
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# OCR support (mandatory — for image-based PDFs)
try:
    from PIL import Image
    import pytesseract
except ImportError as e:
    print("❌ OCR dependencies missing. Install them with:")
    print("   pip install Pillow pytesseract")
    print("   brew install tesseract        # macOS (Tesseract engine)")
    print("")
    print(f"   Error: {e}")
    sys.exit(1)

# ─────────────────────────────────────────────────────────────────────────────
# LOGGING CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# STEP 1: PDF TEXT EXTRACTION (Parallel)
# ─────────────────────────────────────────────────────────────────────────────
def extract_text_from_pdf(filepath: str) -> tuple[str, str]:
    """
    Extract raw text from a single PDF file using PyMuPDF.
    Falls back to OCR (pytesseract) if the page contains mostly images with little/no text.

    Args:
        filepath: Absolute path to the PDF file.

    Returns:
        Tuple of (filename, extracted_text). Returns empty string if extraction fails.
    """
    filename = os.path.basename(filepath)
    min_text_length = 50  # Threshold to trigger OCR fallback per page

    try:
        doc = fitz.open(filepath)
        text_parts = []

        for page in doc:
            page_text = page.get_text().strip()

            # If text is too short, attempt OCR on the rendered page image
            if len(page_text) < min_text_length:
                try:
                    # Render page as image (2x zoom for better OCR accuracy)
                    mat = fitz.Matrix(2.0, 2.0)
                    pix = page.get_pixmap(matrix=mat)
                    img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                    ocr_text = pytesseract.image_to_string(img, lang="ind+eng")
                    page_text = ocr_text.strip() if ocr_text else page_text
                except Exception:
                    pass  # Silently fall back to whatever text was extracted

            text_parts.append(page_text)

        doc.close()
        raw_text = " ".join(text_parts)
        return (filename, raw_text)
    except Exception as e:
        logger.warning(f"⚠️  Failed to extract text from '{filename}': {e}")
        return (filename, "")


def scan_and_extract_parallel(directory: str, max_workers: Optional[int] = None) -> dict[str, str]:
    """
    Scan directory for PDF files and extract text in parallel using ProcessPoolExecutor.

    Args:
        directory: Path to the target directory.
        max_workers: Number of parallel workers. Defaults to CPU count.

    Returns:
        Dictionary mapping filename -> extracted raw text.
    """
    pdf_files = sorted(Path(directory).glob("*.pdf"))

    if not pdf_files:
        logger.error(f"❌ No PDF files found in: {directory}")
        sys.exit(1)

    logger.info(f"📂 Found {len(pdf_files)} PDF file(s) in '{directory}'")

    if max_workers is None:
        max_workers = min(os.cpu_count() or 4, len(pdf_files))

    results = {}
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(extract_text_from_pdf, str(pdf)): pdf
            for pdf in pdf_files
        }
        for future in as_completed(futures):
            filename, text = future.result()
            results[filename] = text

    # Report extraction stats
    successful = sum(1 for t in results.values() if t.strip())
    failed = len(results) - successful
    logger.info(f"✅ Extracted text from {successful} file(s), {failed} failed/empty.")

    return results


# ─────────────────────────────────────────────────────────────────────────────
# STEP 2: DATA CLEANING
# ─────────────────────────────────────────────────────────────────────────────
def clean_text(text: str) -> str:
    """
    Clean extracted text: lowercase, strip excessive whitespace, remove non-printable chars.

    Args:
        text: Raw extracted text.

    Returns:
        Cleaned text string.
    """
    if not text:
        return ""
    # Lowercase
    text = text.lower()
    # Remove non-printable characters
    text = re.sub(r"[^\x20-\x7e\n\t]", " ", text)
    # Collapse multiple whitespace into single space
    text = re.sub(r"\s+", " ", text).strip()
    return text


# ─────────────────────────────────────────────────────────────────────────────
# STEP 3 & 4: VECTORIZATION & SIMILARITY CALCULATION
# ─────────────────────────────────────────────────────────────────────────────
def compute_similarity_matrix(
    filenames: list[str], texts: list[str]
) -> tuple[np.ndarray, list[str]]:
    """
    Vectorize texts using TF-IDF and compute all-to-all cosine similarity.

    This replaces O(N^2) naive comparison with optimized sparse matrix operations
    leveraging C/C++ under the hood via scipy/numpy.

    Args:
        filenames: List of filenames corresponding to texts.
        texts: List of cleaned text strings.

    Returns:
        Tuple of (similarity_matrix as numpy array, valid_filenames list).
    """
    # Filter out empty texts
    valid_pairs = [(f, t) for f, t in zip(filenames, texts) if t.strip()]

    if len(valid_pairs) < 2:
        logger.error("❌ Need at least 2 files with extractable text to compare.")
        sys.exit(1)

    valid_filenames = [p[0] for p in valid_pairs]
    valid_texts = [p[1] for p in valid_pairs]

    logger.info(f"🔬 Vectorizing {len(valid_texts)} document(s) with TF-IDF...")

    # TF-IDF Vectorization with optimized parameters for document comparison
    vectorizer = TfidfVectorizer(
        max_features=50000,       # Cap vocabulary for memory efficiency
        ngram_range=(1, 2),       # Unigrams + bigrams for better similarity detection
        stop_words=None,          # Keep all words (multilingual support)
        sublinear_tf=True,        # Apply sublinear TF scaling
        dtype=np.float32,         # Use float32 for memory efficiency
    )

    tfidf_matrix = vectorizer.fit_transform(valid_texts)
    logger.info(f"   Matrix shape: {tfidf_matrix.shape} (documents × features)")

    # Compute cosine similarity — leverages optimized sparse matrix operations
    logger.info("📊 Computing cosine similarity matrix...")
    sim_matrix = cosine_similarity(tfidf_matrix)

    return sim_matrix, valid_filenames


# ─────────────────────────────────────────────────────────────────────────────
# STEP 5: THRESHOLD FILTERING & OUTPUT
# ─────────────────────────────────────────────────────────────────────────────
def filter_and_format_results(
    sim_matrix: np.ndarray, filenames: list[str], threshold: float
) -> list[dict]:
    """
    Filter similarity pairs above threshold, excluding self-matches.

    Args:
        sim_matrix: NxN cosine similarity matrix.
        filenames: Corresponding filenames.
        threshold: Minimum similarity score (0.0 to 1.0).

    Returns:
        List of dicts with keys: File_1, File_2, Similarity_Percentage.
        Sorted from highest to lowest similarity.
    """
    results = []
    n = len(filenames)

    for i in range(n):
        for j in range(i + 1, n):  # Upper triangle only (avoid duplicates + self-match)
            score = sim_matrix[i][j]
            if score >= threshold:
                results.append({
                    "File_1": filenames[i],
                    "File_2": filenames[j],
                    "Similarity_Percentage": round(score * 100, 2),
                })

    # Sort by similarity descending
    results.sort(key=lambda x: x["Similarity_Percentage"], reverse=True)
    return results


def print_results(results: list[dict], threshold: float) -> None:
    """Print formatted results to console."""
    if not results:
        logger.info(f"\n🎉 No pairs found above {threshold*100:.0f}% similarity threshold.")
        return

    print("\n" + "=" * 80)
    print(f"  📋 SIMILARITY RESULTS (Threshold: ≥ {threshold*100:.0f}%)")
    print(f"     Found {len(results)} pair(s) above threshold")
    print("=" * 80)

    # Header
    print(f"\n  {'File A':<35} {'File B':<35} {'Score':>8}")
    print(f"  {'─' * 35} {'─' * 35} {'─' * 8}")

    for r in results:
        file_a = r["File_1"][:33] + ".." if len(r["File_1"]) > 35 else r["File_1"]
        file_b = r["File_2"][:33] + ".." if len(r["File_2"]) > 35 else r["File_2"]
        score = r["Similarity_Percentage"]

        # Color-code by severity
        if score >= 90:
            indicator = "🔴"
        elif score >= 70:
            indicator = "🟠"
        else:
            indicator = "🟡"

        print(f"  {file_a:<35} {file_b:<35} {indicator} {score:>5.1f}%")

    print(f"\n  {'─' * 80}")
    print(f"  Legend: 🔴 ≥90% (near identical) | 🟠 ≥70% (high similarity) | 🟡 ≥{threshold*100:.0f}%")
    print("=" * 80 + "\n")


def export_to_csv(results: list[dict], output_path: str) -> None:
    """Export results to CSV file."""
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["File_1", "File_2", "Similarity_Percentage"])
        writer.writeheader()
        writer.writerows(results)
    logger.info(f"💾 Results exported to: {output_path}")


# ─────────────────────────────────────────────────────────────────────────────
# CLI ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────
def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="🔍 PDF Similarity Detector — Detect text similarity among PDF files.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python pdf_similarity.py --path ./submissions
  python pdf_similarity.py --path ./submissions --threshold 0.7
  python pdf_similarity.py --path ./submissions --threshold 0.6 --output results.csv
        """,
    )
    parser.add_argument(
        "--path",
        type=str,
        required=True,
        help="Target directory containing PDF files.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Minimum similarity score (0.0 to 1.0). Default: 0.5 (50%%).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Path to export results as CSV file.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Number of parallel workers for PDF extraction. Default: CPU count.",
    )
    return parser.parse_args()


def main() -> None:
    """Main execution pipeline."""
    args = parse_args()

    # Validate inputs
    if not os.path.isdir(args.path):
        logger.error(f"❌ Directory not found: {args.path}")
        sys.exit(1)

    if not (0.0 <= args.threshold <= 1.0):
        logger.error("❌ Threshold must be between 0.0 and 1.0")
        sys.exit(1)

    start_time = time.time()

    print("\n🔍 PDF Similarity Detector")
    print("─" * 40)

    # STEP 1: Scan and extract text in parallel
    raw_texts = scan_and_extract_parallel(args.path, max_workers=args.workers)

    # STEP 2: Clean texts
    logger.info("🧹 Cleaning extracted texts...")
    filenames = list(raw_texts.keys())
    cleaned_texts = [clean_text(raw_texts[f]) for f in filenames]

    # STEP 3 & 4: Vectorize and compute similarity
    sim_matrix, valid_filenames = compute_similarity_matrix(filenames, cleaned_texts)

    # STEP 5: Filter and output
    results = filter_and_format_results(sim_matrix, valid_filenames, args.threshold)

    # Print to console
    print_results(results, args.threshold)

    # Export to CSV if requested
    if args.output:
        export_to_csv(results, args.output)

    elapsed = time.time() - start_time
    logger.info(f"⏱️  Total execution time: {elapsed:.2f}s")


if __name__ == "__main__":
    main()
