# PDF Similarity Detector

Deteksi kemiripan teks antar file PDF dalam satu folder menggunakan TF-IDF vectorization dan cosine similarity. Dilengkapi fitur clustering otomatis untuk mengelompokkan file-file yang mirip secara transitif.

## Fitur

- **Ekstraksi teks paralel** — menggunakan PyMuPDF dengan multiprocessing untuk performa optimal
- **OCR fallback** — otomatis menggunakan Tesseract OCR untuk PDF berbasis gambar/scan
- **TF-IDF + Cosine Similarity** — perbandingan dokumen yang akurat dengan n-gram (unigram + bigram)
- **Clustering otomatis** — pengelompokan file mirip menggunakan algoritma Union-Find
- **Multi-format output** — CSV, HTML (interaktif dengan filter & search), Markdown, JSON
- **Zero-config setup** — cukup jalankan `run.sh`, virtual environment dan dependencies otomatis terinstall

## Prasyarat

- Python 3.10+
- [Tesseract OCR](https://github.com/tesseract-ocr/tesseract) (untuk PDF berbasis gambar)

### Install Tesseract

```bash
# macOS
brew install tesseract

# Ubuntu/Debian
sudo apt install tesseract-ocr tesseract-ocr-ind

# Windows (download installer)
# https://github.com/UB-Mannheim/tesseract/wiki
```

## Quick Start

```bash
# Clone repository
git clone https://github.com/kusnandardev/pdf-similarity.git
cd pdf-similarity

# Jalankan (virtual environment otomatis dibuat pada run pertama)
chmod +x run.sh
./run.sh /path/to/pdf-folder
```

## Penggunaan

### Menggunakan Runner Script (Rekomendasi)

```bash
# Default threshold 50%
./run.sh ./submissions

# Custom threshold 70%
./run.sh ./submissions 0.7

# Custom threshold + custom output filename
./run.sh ./submissions 0.7 hasil.csv
```

Runner script akan otomatis:
1. Membuat virtual environment (run pertama)
2. Install dependencies
3. Menjalankan similarity detection
4. Menjalankan clustering
5. Menghasilkan file CSV + HTML

### Menggunakan Python Langsung

```bash
# Similarity detection
python pdf_similarity.py --path ./submissions --threshold 0.7 --output results.csv

# Clustering dari hasil similarity
python cluster_results.py --input results.csv --output clusters.html --pdf-path ./submissions
```

## Output

Setelah dijalankan, tool menghasilkan 3 file:

| File | Deskripsi |
|------|-----------|
| `<folder>.csv` | Pasangan file dengan skor kemiripan |
| `<folder>_cluster.csv` | Hasil clustering dalam format CSV |
| `<folder>_cluster.html` | Laporan HTML interaktif (buka di browser) |

### Contoh Output Console

```
══════════════════════════════════════════════════════════════════════════════════
  📋 SIMILARITY RESULTS (Threshold: ≥ 70%)
     Found 5 pair(s) above threshold
══════════════════════════════════════════════════════════════════════════════════

  File A                              File B                              Score
  ─────────────────────────────────── ─────────────────────────────────── ────────
  dokumen_A.pdf                       dokumen_B.pdf                       🔴  95.2%
  dokumen_C.pdf                       dokumen_D.pdf                       🟠  78.4%
```

### Severity Indicator

| Indicator | Range | Keterangan |
|-----------|-------|------------|
| 🔴 | ≥ 90% | Sangat mirip (hampir identik) |
| 🟠 | 70–89% | Kemiripan tinggi |
| 🟡 | < 70% | Mirip (di atas threshold) |

## CLI Reference

### pdf_similarity.py

```
python pdf_similarity.py --path <dir> [--threshold 0.5] [--output file.csv] [--workers N]
```

| Argumen | Default | Deskripsi |
|---------|---------|-----------|
| `--path` | (wajib) | Direktori berisi file PDF |
| `--threshold` | `0.5` | Skor minimum (0.0–1.0) |
| `--output` | — | Path output CSV |
| `--workers` | CPU count | Jumlah parallel worker |

### cluster_results.py

```
python cluster_results.py --input <file.csv> [--threshold 50] [--output file] [--format fmt] [--pdf-path dir]
```

| Argumen | Default | Deskripsi |
|---------|---------|-----------|
| `--input` | (wajib) | File CSV hasil similarity |
| `--threshold` | `50` | Minimum similarity % untuk clustering (0–100) |
| `--output` | — | Path output (format auto-detect dari ekstensi) |
| `--format` | auto | `csv`, `markdown`, `json`, `html`, `console` |
| `--pdf-path` | — | Path folder PDF (untuk link di HTML) |

## Cara Kerja

```
PDF Files → Text Extraction (PyMuPDF + OCR) → Cleaning → TF-IDF Vectorization
         → Cosine Similarity Matrix → Threshold Filtering → Clustering (Union-Find)
         → Output (CSV / HTML / Markdown / JSON)
```

1. **Ekstraksi Teks** — Membaca teks dari setiap PDF secara paralel. Jika halaman minim teks (< 50 karakter), otomatis fallback ke OCR.
2. **Pembersihan** — Lowercase, hapus karakter non-printable, normalisasi whitespace.
3. **Vektorisasi** — TF-IDF dengan max 50.000 fitur, unigram + bigram, sublinear TF scaling.
4. **Similarity** — Cosine similarity matrix (sparse matrix operation via scikit-learn).
5. **Clustering** — Union-Find mengelompokkan file yang mirip secara transitif (A~B dan B~C → {A,B,C}).

## Struktur Project

```
pdf-similarity/
├── run.sh                 # Runner script (setup + execute)
├── pdf_similarity.py      # Core similarity detection
├── cluster_results.py     # Clustering & reporting
├── requirements.txt       # Python dependencies
└── README.md
```

## Dependencies

| Package | Fungsi |
|---------|--------|
| PyMuPDF | Ekstraksi teks PDF (cepat) |
| scikit-learn | TF-IDF vectorization & cosine similarity |
| numpy | Operasi matrix |
| Pillow | Konversi halaman PDF ke image (untuk OCR) |
| pytesseract | OCR engine wrapper |

## Lisensi

MIT License — bebas digunakan, dimodifikasi, dan didistribusikan.

## Author

**Toni Kusnandar** — [GitHub](https://github.com/kusnandardev)
