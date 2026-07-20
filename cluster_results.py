#!/usr/bin/env python3
"""
PDF Similarity Cluster Analyzer
================================
Reads the CSV output from pdf_similarity.py and groups files into clusters
using Union-Find (Disjoint Set Union) algorithm.

Files that are transitively similar (A~B and B~C → A,B,C in same cluster)
are grouped together.

Usage:
    python cluster_results.py --input day1.csv
    python cluster_results.py --input day1.csv --threshold 90
    python cluster_results.py --input day1.csv --output clusters.csv
    python cluster_results.py --input day1.csv --format markdown --output report.md

Author: Auto-generated
"""

import argparse
import csv
import json
import os
import sys
from collections import defaultdict
from pathlib import Path


# ─────────────────────────────────────────────────────────────────────────────
# UNION-FIND DATA STRUCTURE
# ─────────────────────────────────────────────────────────────────────────────
class UnionFind:
    """Disjoint Set Union with path compression and union by rank."""

    def __init__(self):
        self.parent = {}
        self.rank = {}

    def find(self, x):
        """Find root with path compression."""
        if x not in self.parent:
            self.parent[x] = x
            self.rank[x] = 0
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]

    def union(self, x, y):
        """Union by rank."""
        rx, ry = self.find(x), self.find(y)
        if rx == ry:
            return
        if self.rank[rx] < self.rank[ry]:
            rx, ry = ry, rx
        self.parent[ry] = rx
        if self.rank[rx] == self.rank[ry]:
            self.rank[rx] += 1


# ─────────────────────────────────────────────────────────────────────────────
# CORE LOGIC
# ─────────────────────────────────────────────────────────────────────────────
def load_similarity_csv(filepath: str) -> list[dict]:
    """Load similarity pairs from CSV file."""
    pairs = []
    with open(filepath, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            pairs.append({
                "file_1": row["File_1"].strip(),
                "file_2": row["File_2"].strip(),
                "similarity": float(row["Similarity_Percentage"]),
            })
    return pairs


def build_clusters(pairs: list[dict], threshold: float = 0.0) -> dict[str, list[str]]:
    """
    Build clusters using Union-Find from similarity pairs.

    Args:
        pairs: List of similarity pair dicts.
        threshold: Minimum similarity percentage to consider (0-100).

    Returns:
        Dict mapping cluster_root -> list of filenames in cluster.
    """
    uf = UnionFind()

    for pair in pairs:
        if pair["similarity"] >= threshold:
            uf.union(pair["file_1"], pair["file_2"])

    # Group by root
    clusters = defaultdict(set)
    all_files = set()
    for pair in pairs:
        if pair["similarity"] >= threshold:
            all_files.add(pair["file_1"])
            all_files.add(pair["file_2"])

    for f in all_files:
        root = uf.find(f)
        clusters[root].add(f)

    # Convert sets to sorted lists, filter single-file clusters
    result = {}
    for root, members in clusters.items():
        if len(members) >= 2:
            result[root] = sorted(members)

    return result


def compute_cluster_stats(clusters: dict, pairs: list[dict]) -> list[dict]:
    """
    Compute statistics for each cluster.

    Returns list of cluster info dicts sorted by size (desc) then avg similarity (desc).
    """
    cluster_info = []

    for idx, (root, members) in enumerate(clusters.items(), 1):
        member_set = set(members)

        # Find all similarity scores within this cluster
        internal_scores = []
        for pair in pairs:
            if pair["file_1"] in member_set and pair["file_2"] in member_set:
                internal_scores.append(pair["similarity"])

        avg_sim = sum(internal_scores) / len(internal_scores) if internal_scores else 0
        min_sim = min(internal_scores) if internal_scores else 0
        max_sim = max(internal_scores) if internal_scores else 0

        cluster_info.append({
            "cluster_id": idx,
            "size": len(members),
            "members": members,
            "avg_similarity": round(avg_sim, 2),
            "min_similarity": round(min_sim, 2),
            "max_similarity": round(max_sim, 2),
            "num_pairs": len(internal_scores),
        })

    # Sort: largest clusters first, then highest avg similarity
    cluster_info.sort(key=lambda x: (-x["size"], -x["avg_similarity"]))

    # Re-number after sort
    for i, c in enumerate(cluster_info, 1):
        c["cluster_id"] = i

    return cluster_info


def extract_nim(filename: str) -> str:
    """Extract NIM (student ID) from filename pattern like '251011401234_...'."""
    parts = filename.split("_")
    if parts and parts[0].isdigit() and len(parts[0]) >= 9:
        return parts[0]
    return ""


def extract_name(filename: str) -> str:
    """Try to extract student name from filename."""
    # Pattern: NIM_Name... or NIM_Assignment_Name...
    # Grab text after last " - " which is usually the uploader name
    if " - " in filename:
        name_part = filename.rsplit(" - ", 1)[-1]
        # Remove .pdf extension
        name_part = name_part.replace(".pdf", "").strip()
        return name_part
    return filename.replace(".pdf", "")


# ─────────────────────────────────────────────────────────────────────────────
# OUTPUT FORMATTERS
# ─────────────────────────────────────────────────────────────────────────────
def print_console_report(cluster_info: list[dict], threshold: float) -> None:
    """Print formatted report to console."""
    total_students = sum(c["size"] for c in cluster_info)

    print("\n" + "=" * 80)
    print(f"  📊 CLUSTERING REPORT (Threshold: ≥ {threshold:.0f}%)")
    print(f"     {len(cluster_info)} cluster(s) | {total_students} file(s) terlibat")
    print("=" * 80)

    for c in cluster_info:
        severity = "🔴" if c["avg_similarity"] >= 90 else "🟠" if c["avg_similarity"] >= 70 else "🟡"

        print(f"\n  {severity} Cluster {c['cluster_id']} — {c['size']} anggota "
              f"(Avg: {c['avg_similarity']:.1f}% | Range: {c['min_similarity']:.1f}%-{c['max_similarity']:.1f}%)")
        print(f"  {'─' * 70}")

        for i, member in enumerate(c["members"], 1):
            nim = extract_nim(member)
            name = extract_name(member)
            display = f"{nim} - {name}" if nim else name
            # Truncate for display
            if len(display) > 65:
                display = display[:62] + "..."
            print(f"    {i:>2}. {display}")

    # Summary
    print(f"\n{'=' * 80}")
    print("  📋 RINGKASAN:")
    severe = [c for c in cluster_info if c["avg_similarity"] >= 90]
    high = [c for c in cluster_info if 70 <= c["avg_similarity"] < 90]
    moderate = [c for c in cluster_info if c["avg_similarity"] < 70]
    print(f"     🔴 Sangat Mirip (≥90%): {len(severe)} cluster ({sum(c['size'] for c in severe)} mahasiswa)")
    print(f"     🟠 Mirip Tinggi (70-89%): {len(high)} cluster ({sum(c['size'] for c in high)} mahasiswa)")
    print(f"     🟡 Mirip (< 70%): {len(moderate)} cluster ({sum(c['size'] for c in moderate)} mahasiswa)")
    print("=" * 80 + "\n")


def export_csv(cluster_info: list[dict], output_path: str) -> None:
    """Export clusters to CSV file."""
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Cluster_ID", "Cluster_Size", "Avg_Similarity", "Min_Similarity",
            "Max_Similarity", "NIM", "Filename", "Student_Name"
        ])
        for c in cluster_info:
            for member in c["members"]:
                writer.writerow([
                    c["cluster_id"],
                    c["size"],
                    c["avg_similarity"],
                    c["min_similarity"],
                    c["max_similarity"],
                    extract_nim(member),
                    member,
                    extract_name(member),
                ])
    print(f"💾 CSV exported to: {output_path}")


def export_markdown(cluster_info: list[dict], output_path: str, threshold: float) -> None:
    """Export clusters to Markdown report."""
    total_students = sum(c["size"] for c in cluster_info)

    lines = []
    lines.append(f"# Laporan Clustering Kemiripan PDF")
    lines.append(f"")
    lines.append(f"**Threshold:** ≥ {threshold:.0f}%  ")
    lines.append(f"**Total Cluster:** {len(cluster_info)}  ")
    lines.append(f"**Total Mahasiswa Terlibat:** {total_students}")
    lines.append("")

    # Summary table
    severe = [c for c in cluster_info if c["avg_similarity"] >= 90]
    high = [c for c in cluster_info if 70 <= c["avg_similarity"] < 90]
    moderate = [c for c in cluster_info if c["avg_similarity"] < 70]

    lines.append("## Ringkasan")
    lines.append("")
    lines.append("| Kategori | Cluster | Mahasiswa |")
    lines.append("|----------|---------|-----------|")
    lines.append(f"| 🔴 Sangat Mirip (≥90%) | {len(severe)} | {sum(c['size'] for c in severe)} |")
    lines.append(f"| 🟠 Mirip Tinggi (70-89%) | {len(high)} | {sum(c['size'] for c in high)} |")
    lines.append(f"| 🟡 Mirip (<70%) | {len(moderate)} | {sum(c['size'] for c in moderate)} |")
    lines.append("")
    lines.append("---")
    lines.append("")

    # Detail per cluster
    lines.append("## Detail Per Cluster")
    lines.append("")

    for c in cluster_info:
        severity = "🔴" if c["avg_similarity"] >= 90 else "🟠" if c["avg_similarity"] >= 70 else "🟡"
        lines.append(f"### {severity} Cluster {c['cluster_id']} — {c['size']} anggota")
        lines.append(f"")
        lines.append(f"**Avg Similarity:** {c['avg_similarity']:.1f}% | "
                     f"**Range:** {c['min_similarity']:.1f}% - {c['max_similarity']:.1f}%")
        lines.append("")
        lines.append("| No | NIM | Nama | File |")
        lines.append("|----|-----|------|------|")

        for i, member in enumerate(c["members"], 1):
            nim = extract_nim(member)
            name = extract_name(member)
            lines.append(f"| {i} | {nim} | {name} | {member} |")

        lines.append("")
        lines.append("---")
        lines.append("")

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"💾 Markdown report exported to: {output_path}")


def export_json(cluster_info: list[dict], output_path: str, pdf_base_path: str = "") -> None:
    """Export clusters to JSON file."""
    output = []
    for c in cluster_info:
        output.append({
            "cluster_id": c["cluster_id"],
            "size": c["size"],
            "avg_similarity": c["avg_similarity"],
            "min_similarity": c["min_similarity"],
            "max_similarity": c["max_similarity"],
            "members": [
                {
                    "nim": extract_nim(m),
                    "name": extract_name(m),
                    "filename": m,
                    "path": os.path.join(pdf_base_path, m) if pdf_base_path else m,
                }
                for m in c["members"]
            ],
        })

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print(f"💾 JSON exported to: {output_path}")


def export_html(cluster_info: list[dict], output_path: str, threshold: float, pdf_base_path: str = "") -> None:
    """Export clusters to HTML file with clickable PDF links."""
    import urllib.parse

    total_students = sum(c["size"] for c in cluster_info)
    severe = [c for c in cluster_info if c["avg_similarity"] >= 90]
    high = [c for c in cluster_info if 70 <= c["avg_similarity"] < 90]
    moderate = [c for c in cluster_info if c["avg_similarity"] < 70]

    def make_link(filename: str) -> str:
        """Generate a file:// URL for opening the PDF in browser."""
        if pdf_base_path:
            full_path = os.path.abspath(os.path.join(pdf_base_path, filename))
        else:
            full_path = os.path.abspath(filename)
        file_url = "file://" + urllib.parse.quote(full_path)
        return file_url

    html = f"""<!DOCTYPE html>
<html lang="id">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Laporan Clustering Kemiripan PDF</title>
    <style>
        * {{ margin: 0; padding: 0; box-sizing: border-box; }}
        body {{
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            background: #f5f5f5;
            color: #333;
            padding: 2rem;
            line-height: 1.6;
        }}
        .container {{ max-width: 1200px; margin: 0 auto; }}
        h1 {{
            font-size: 1.8rem;
            margin-bottom: 0.5rem;
            color: #1a1a1a;
        }}
        .subtitle {{
            color: #666;
            margin-bottom: 2rem;
            font-size: 0.95rem;
        }}
        .summary {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 1rem;
            margin-bottom: 2rem;
        }}
        .summary-card {{
            background: white;
            border-radius: 8px;
            padding: 1.2rem;
            box-shadow: 0 1px 3px rgba(0,0,0,0.1);
            text-align: center;
        }}
        .summary-card .number {{
            font-size: 2rem;
            font-weight: bold;
            color: #333;
        }}
        .summary-card .label {{ color: #666; font-size: 0.85rem; }}
        .summary-card.severe .number {{ color: #dc2626; }}
        .summary-card.high .number {{ color: #ea580c; }}
        .summary-card.moderate .number {{ color: #ca8a04; }}

        .cluster {{
            background: white;
            border-radius: 8px;
            margin-bottom: 1.5rem;
            box-shadow: 0 1px 3px rgba(0,0,0,0.1);
            overflow: hidden;
        }}
        .cluster-header {{
            padding: 1rem 1.5rem;
            cursor: pointer;
            display: flex;
            justify-content: space-between;
            align-items: center;
            border-bottom: 1px solid #eee;
            user-select: none;
        }}
        .cluster-header:hover {{ background: #fafafa; }}
        .cluster-header .left {{ display: flex; align-items: center; gap: 0.75rem; }}
        .cluster-header .badge {{
            display: inline-flex;
            align-items: center;
            padding: 0.2rem 0.6rem;
            border-radius: 4px;
            font-size: 0.8rem;
            font-weight: 600;
        }}
        .badge.severe {{ background: #fef2f2; color: #dc2626; }}
        .badge.high {{ background: #fff7ed; color: #ea580c; }}
        .badge.moderate {{ background: #fefce8; color: #ca8a04; }}
        .cluster-header .meta {{ color: #888; font-size: 0.85rem; }}
        .cluster-header .toggle {{ font-size: 1.2rem; color: #999; transition: transform 0.2s; }}
        .cluster.open .toggle {{ transform: rotate(90deg); }}

        .cluster-body {{
            display: none;
            padding: 0;
        }}
        .cluster.open .cluster-body {{ display: block; }}

        table {{
            width: 100%;
            border-collapse: collapse;
        }}
        th {{
            background: #f9fafb;
            text-align: left;
            padding: 0.6rem 1rem;
            font-size: 0.8rem;
            text-transform: uppercase;
            color: #666;
            border-bottom: 1px solid #eee;
        }}
        td {{
            padding: 0.6rem 1rem;
            border-bottom: 1px solid #f3f3f3;
            font-size: 0.9rem;
        }}
        tr:last-child td {{ border-bottom: none; }}
        tr:hover td {{ background: #f9fafb; }}

        a.pdf-link {{
            color: #2563eb;
            text-decoration: none;
            font-weight: 500;
        }}
        a.pdf-link:hover {{
            text-decoration: underline;
            color: #1d4ed8;
        }}
        .nim {{ font-family: monospace; color: #666; font-size: 0.85rem; }}

        .filter-bar {{
            display: flex;
            gap: 0.5rem;
            margin-bottom: 1.5rem;
            flex-wrap: wrap;
        }}
        .filter-btn {{
            padding: 0.5rem 1rem;
            border: 1px solid #ddd;
            border-radius: 6px;
            background: white;
            cursor: pointer;
            font-size: 0.85rem;
            transition: all 0.15s;
        }}
        .filter-btn:hover {{ border-color: #999; }}
        .filter-btn.active {{ background: #333; color: white; border-color: #333; }}

        .search-box {{
            padding: 0.5rem 1rem;
            border: 1px solid #ddd;
            border-radius: 6px;
            font-size: 0.85rem;
            width: 250px;
        }}
        .search-box:focus {{ outline: none; border-color: #2563eb; }}
    </style>
</head>
<body>
    <div class="container">
        <h1>📊 Laporan Clustering Kemiripan PDF</h1>
        <p class="subtitle">Threshold: ≥ {threshold:.0f}% | {len(cluster_info)} cluster | {total_students} mahasiswa terlibat</p>

        <div class="summary">
            <div class="summary-card severe">
                <div class="number">{len(severe)}</div>
                <div class="label">🔴 Sangat Mirip (≥90%)<br>{sum(c['size'] for c in severe)} mahasiswa</div>
            </div>
            <div class="summary-card high">
                <div class="number">{len(high)}</div>
                <div class="label">🟠 Mirip Tinggi (70-89%)<br>{sum(c['size'] for c in high)} mahasiswa</div>
            </div>
            <div class="summary-card moderate">
                <div class="number">{len(moderate)}</div>
                <div class="label">🟡 Mirip (<70%)<br>{sum(c['size'] for c in moderate)} mahasiswa</div>
            </div>
            <div class="summary-card">
                <div class="number">{total_students}</div>
                <div class="label">Total Mahasiswa<br>Terlibat</div>
            </div>
        </div>

        <div class="filter-bar">
            <button class="filter-btn active" onclick="filterClusters('all')">Semua</button>
            <button class="filter-btn" onclick="filterClusters('severe')">🔴 ≥90%</button>
            <button class="filter-btn" onclick="filterClusters('high')">🟠 70-89%</button>
            <button class="filter-btn" onclick="filterClusters('moderate')">🟡 <70%</button>
            <input type="text" class="search-box" placeholder="🔍 Cari NIM atau nama..." oninput="searchClusters(this.value)">
        </div>

"""

    # Generate cluster cards
    for c in cluster_info:
        if c["avg_similarity"] >= 90:
            severity_class = "severe"
            severity_label = "≥90%"
        elif c["avg_similarity"] >= 70:
            severity_class = "high"
            severity_label = "70-89%"
        else:
            severity_class = "moderate"
            severity_label = "<70%"

        html += f"""
        <div class="cluster" data-severity="{severity_class}">
            <div class="cluster-header" onclick="toggleCluster(this)">
                <div class="left">
                    <span class="badge {severity_class}">{severity_label}</span>
                    <strong>Cluster {c['cluster_id']}</strong> — {c['size']} anggota
                </div>
                <div style="display:flex;align-items:center;gap:1rem;">
                    <span class="meta">Avg: {c['avg_similarity']:.1f}% | Range: {c['min_similarity']:.1f}%-{c['max_similarity']:.1f}%</span>
                    <span class="toggle">▶</span>
                </div>
            </div>
            <div class="cluster-body">
                <table>
                    <thead>
                        <tr><th>#</th><th>NIM</th><th>Nama</th><th>File (klik untuk buka)</th></tr>
                    </thead>
                    <tbody>
"""
        for i, member in enumerate(c["members"], 1):
            nim = extract_nim(member)
            name = extract_name(member)
            link = make_link(member)
            html += f'                        <tr><td>{i}</td><td class="nim">{nim}</td><td>{name}</td><td><a href="{link}" class="pdf-link" target="_blank">{member}</a></td></tr>\n'

        html += """                    </tbody>
                </table>
            </div>
        </div>
"""

    html += """
    </div>

    <script>
        function toggleCluster(header) {
            header.parentElement.classList.toggle('open');
        }

        function filterClusters(severity) {
            document.querySelectorAll('.filter-btn').forEach(b => b.classList.remove('active'));
            event.target.classList.add('active');

            document.querySelectorAll('.cluster').forEach(el => {
                if (severity === 'all' || el.dataset.severity === severity) {
                    el.style.display = '';
                } else {
                    el.style.display = 'none';
                }
            });
        }

        function searchClusters(query) {
            query = query.toLowerCase().trim();
            document.querySelectorAll('.cluster').forEach(el => {
                if (!query || el.textContent.toLowerCase().includes(query)) {
                    el.style.display = '';
                } else {
                    el.style.display = 'none';
                }
            });
            // Reset filter buttons
            if (query) {
                document.querySelectorAll('.filter-btn').forEach(b => b.classList.remove('active'));
            }
        }

        // Open all clusters by default for quick scanning
        // document.querySelectorAll('.cluster').forEach(el => el.classList.add('open'));
    </script>
</body>
</html>
"""

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)

    print(f"💾 HTML report exported to: {output_path}")
    print(f"   Buka di browser: file://{os.path.abspath(output_path)}")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="📊 Cluster PDF similarity results using Union-Find algorithm.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python cluster_results.py --input day1.csv
  python cluster_results.py --input day1.csv --threshold 90
  python cluster_results.py --input day1.csv --format csv --output clusters.csv
  python cluster_results.py --input day1.csv --format markdown --output report.md
  python cluster_results.py --input day1.csv --format json --output clusters.json
  python cluster_results.py --input day1.csv --format html --output report.html --pdf-path ./submissions
        """,
    )
    parser.add_argument(
        "--input", "-i",
        type=str,
        required=True,
        help="Path to similarity CSV file (output from pdf_similarity.py).",
    )
    parser.add_argument(
        "--threshold", "-t",
        type=float,
        default=50.0,
        help="Minimum similarity %% to include in clustering (0-100). Default: 50.",
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        default=None,
        help="Output file path. Format auto-detected from extension, or use --format.",
    )
    parser.add_argument(
        "--format", "-f",
        type=str,
        choices=["csv", "markdown", "json", "html", "console"],
        default=None,
        help="Output format. Default: console (+ file format if --output given).",
    )
    parser.add_argument(
        "--pdf-path", "-p",
        type=str,
        default="",
        help="Path to the folder containing PDF files (for generating clickable links in HTML output).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Validate input
    if not Path(args.input).exists():
        print(f"❌ File not found: {args.input}")
        sys.exit(1)

    if not (0 <= args.threshold <= 100):
        print("❌ Threshold must be between 0 and 100")
        sys.exit(1)

    # Load data
    print(f"\n📂 Loading similarity data from: {args.input}")
    pairs = load_similarity_csv(args.input)
    print(f"   Found {len(pairs)} pair(s)")

    # Build clusters
    clusters = build_clusters(pairs, threshold=args.threshold)

    if not clusters:
        print(f"\n🎉 No clusters found at threshold ≥ {args.threshold:.0f}%")
        sys.exit(0)

    # Compute stats
    cluster_info = compute_cluster_stats(clusters, pairs)

    # Always print to console
    print_console_report(cluster_info, args.threshold)

    # Export if output specified
    if args.output:
        output_path = args.output
        fmt = args.format
        pdf_path = args.pdf_path

        # Auto-detect format from extension
        if fmt is None:
            ext = Path(output_path).suffix.lower()
            fmt = {".csv": "csv", ".md": "markdown", ".json": "json", ".html": "html"}.get(ext, "csv")

        if fmt == "csv":
            export_csv(cluster_info, output_path)
        elif fmt == "markdown":
            export_markdown(cluster_info, output_path, args.threshold)
        elif fmt == "json":
            export_json(cluster_info, output_path, pdf_path)
        elif fmt == "html":
            export_html(cluster_info, output_path, args.threshold, pdf_path)


if __name__ == "__main__":
    main()
