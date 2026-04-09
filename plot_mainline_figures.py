import csv
import os
from typing import Dict, List, Tuple


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(BASE_DIR, "results")
FIGURES_DIR = os.path.join(RESULTS_DIR, "figures")


def read_summary(dataset: str) -> List[Dict[str, float]]:
    path = os.path.join(RESULTS_DIR, f"{dataset}_mainline_summary.csv")
    rows: List[Dict[str, float]] = []
    with open(path, mode="r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            parsed = {k: (int(v) if k == "r" else float(v)) for k, v in row.items()}
            rows.append(parsed)
    return rows


def _min_max(values: List[float]) -> Tuple[float, float]:
    mn, mx = min(values), max(values)
    if mn == mx:
        return mn - 1.0, mx + 1.0
    return mn, mx


def _polyline(points: List[Tuple[float, float]], color: str, width: int = 2) -> str:
    coord_str = " ".join([f"{x:.2f},{y:.2f}" for x, y in points])
    return f'<polyline fill="none" stroke="{color}" stroke-width="{width}" points="{coord_str}" />'


def _text(x: float, y: float, s: str, size: int = 13, anchor: str = "start", weight: str = "normal") -> str:
    return (
        f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" '
        f'font-family="Arial, sans-serif" text-anchor="{anchor}" font-weight="{weight}">{s}</text>'
    )


def read_generic_csv(path: str) -> List[Dict[str, float]]:
    rows: List[Dict[str, float]] = []
    with open(path, mode="r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            parsed: Dict[str, float] = {}
            for k, v in row.items():
                try:
                    parsed[k] = float(v)
                except (TypeError, ValueError):
                    parsed[k] = v
            rows.append(parsed)
    return rows


def _panel_svg(
    x0: float,
    y0: float,
    w: float,
    h: float,
    title: str,
    r_values: List[int],
    h_values: List[float],
    n_values: List[float],
) -> str:
    pad_l, pad_r, pad_t, pad_b = 55.0, 18.0, 28.0, 35.0
    px0, py0 = x0 + pad_l, y0 + pad_t
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b

    y_min, y_max = _min_max(h_values + n_values)
    x_min, x_max = float(min(r_values)), float(max(r_values))

    def sx(v: float) -> float:
        return px0 + (v - x_min) * pw / (x_max - x_min)

    def sy(v: float) -> float:
        return py0 + ph - (v - y_min) * ph / (y_max - y_min)

    h_points = [(sx(r), sy(v)) for r, v in zip(r_values, h_values)]
    n_points = [(sx(r), sy(v)) for r, v in zip(r_values, n_values)]

    parts = []
    parts.append(f'<rect x="{x0:.2f}" y="{y0:.2f}" width="{w:.2f}" height="{h:.2f}" fill="white" stroke="#dddddd"/>')
    parts.append(_text(x0 + w / 2, y0 + 18, title, size=14, anchor="middle", weight="bold"))

    parts.append(f'<line x1="{px0:.2f}" y1="{py0 + ph:.2f}" x2="{px0 + pw:.2f}" y2="{py0 + ph:.2f}" stroke="#333"/>')
    parts.append(f'<line x1="{px0:.2f}" y1="{py0:.2f}" x2="{px0:.2f}" y2="{py0 + ph:.2f}" stroke="#333"/>')

    for t in [0.0, 0.5, 1.0]:
        yv = y_min + (y_max - y_min) * t
        yy = sy(yv)
        parts.append(f'<line x1="{px0:.2f}" y1="{yy:.2f}" x2="{px0 + pw:.2f}" y2="{yy:.2f}" stroke="#eeeeee"/>')
        parts.append(_text(px0 - 8, yy + 4, f"{yv:.4g}", size=11, anchor="end"))

    for rv in [r_values[0], r_values[len(r_values) // 2], r_values[-1]]:
        xx = sx(float(rv))
        parts.append(f'<line x1="{xx:.2f}" y1="{py0:.2f}" x2="{xx:.2f}" y2="{py0 + ph:.2f}" stroke="#f2f2f2"/>')
        parts.append(_text(xx, py0 + ph + 18, str(rv), size=11, anchor="middle"))

    parts.append(_polyline(h_points, "#1f77b4"))
    parts.append(_polyline(n_points, "#d62728"))
    return "\n".join(parts)


def save_metric_svg(
    datasets: List[str],
    horw_key: str,
    nbhorw_key: str,
    title: str,
    filename: str,
    output_dir: str = FIGURES_DIR,
):
    width = max(420, 700 * len(datasets))
    height = 460
    panel_w = (width - 60) / len(datasets)
    x_start = 20
    y_start = 45

    svg_parts = []
    svg_parts.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">')
    svg_parts.append(f'<rect width="{width}" height="{height}" fill="white"/>')
    svg_parts.append(_text(width / 2, 28, title, size=18, anchor="middle", weight="bold"))
    svg_parts.append(_text(60, 420, "Budget r", size=12))

    # legend
    svg_parts.append('<line x1="1120" y1="24" x2="1160" y2="24" stroke="#1f77b4" stroke-width="3"/>')
    svg_parts.append(_text(1168, 28, "HO-RW", size=12))
    svg_parts.append('<line x1="1240" y1="24" x2="1280" y2="24" stroke="#d62728" stroke-width="3"/>')
    svg_parts.append(_text(1288, 28, "NB-HO-RW", size=12))

    for i, ds in enumerate(datasets):
        rows = read_summary(ds)
        r_values = [int(x["r"]) for x in rows]
        h_values = [float(x[horw_key]) for x in rows]
        n_values = [float(x[nbhorw_key]) for x in rows]
        x0 = x_start + i * panel_w
        svg_parts.append(_panel_svg(x0, y_start, panel_w - 20, 360, ds, r_values, h_values, n_values))

    svg_parts.append("</svg>")
    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, filename)
    with open(out_path, mode="w", encoding="utf-8") as f:
        f.write("\n".join(svg_parts))
    return out_path


def _circle(x: float, y: float, r: float, color: str) -> str:
    return f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r:.2f}" fill="{color}" />'


def _error_bar(x: float, y_lo: float, y_hi: float, color: str) -> str:
    return (
        f'<line x1="{x:.2f}" y1="{y_lo:.2f}" x2="{x:.2f}" y2="{y_hi:.2f}" stroke="{color}" stroke-width="1.5" />'
        f'<line x1="{x - 5:.2f}" y1="{y_lo:.2f}" x2="{x + 5:.2f}" y2="{y_lo:.2f}" stroke="{color}" stroke-width="1.5" />'
        f'<line x1="{x - 5:.2f}" y1="{y_hi:.2f}" x2="{x + 5:.2f}" y2="{y_hi:.2f}" stroke="{color}" stroke-width="1.5" />'
    )


def _synthetic_panel_axes(parts: List[str], x0: float, y0: float, w: float, h: float,
                          x_values: List[float], y_values: List[float],
                          x_label: str, y_label: str, subtitle: str,
                          zero_line: bool = False):
    x_min, x_max = _min_max(x_values)
    y_min, y_max = _min_max(y_values)
    pad = 0.1 * (y_max - y_min if y_max > y_min else 1.0)
    y_min -= pad
    y_max += pad

    def sx(v: float) -> float:
        return x0 + (v - x_min) * w / (x_max - x_min)

    def sy(v: float) -> float:
        return y0 + h - (v - y_min) * h / (y_max - y_min)

    parts.append(f'<rect x="{x0:.2f}" y="{y0:.2f}" width="{w:.2f}" height="{h:.2f}" fill="white" stroke="#dddddd"/>')
    parts.append(_text(x0 + w / 2, y0 - 12, subtitle, size=13, anchor="middle", weight="bold"))
    parts.append(f'<line x1="{x0:.2f}" y1="{y0 + h:.2f}" x2="{x0 + w:.2f}" y2="{y0 + h:.2f}" stroke="#333"/>')
    parts.append(f'<line x1="{x0:.2f}" y1="{y0:.2f}" x2="{x0:.2f}" y2="{y0 + h:.2f}" stroke="#333"/>')
    parts.append(_text(x0 + w / 2, y0 + h + 30, x_label, size=12, anchor="middle"))
    parts.append(_text(x0 - 50, y0 + h / 2, y_label, size=12, anchor="middle"))

    if zero_line:
        yy = sy(0.0)
        parts.append(f'<line x1="{x0:.2f}" y1="{yy:.2f}" x2="{x0 + w:.2f}" y2="{yy:.2f}" stroke="#bbbbbb" stroke-dasharray="6,4"/>')

    for t in [0.0, 0.25, 0.5, 0.75, 1.0]:
        yv = y_min + (y_max - y_min) * t
        yy = sy(yv)
        parts.append(f'<line x1="{x0:.2f}" y1="{yy:.2f}" x2="{x0 + w:.2f}" y2="{yy:.2f}" stroke="#eeeeee"/>')
        parts.append(_text(x0 - 10, yy + 4, f"{yv:.4f}", size=10, anchor="end"))

    for xv in x_values:
        xx = sx(xv)
        parts.append(f'<line x1="{xx:.2f}" y1="{y0:.2f}" x2="{xx:.2f}" y2="{y0 + h:.2f}" stroke="#f5f5f5"/>')
        parts.append(_text(xx, y0 + h + 18, f"{xv:.3f}", size=10, anchor="middle"))

    return sx, sy


def save_synthetic_redundancy_svg(
    summary_csv: str,
    filename: str = "synthetic_overlap_tradeoff.svg",
    output_dir: str = FIGURES_DIR,
):
    rows = read_generic_csv(summary_csv)
    rows.sort(key=lambda x: float(x["mean_pairwise_overlap_redundancy"]))

    x_values = [float(r["mean_pairwise_overlap_redundancy"]) for r in rows]
    cov_values = [float(r["mean_coverage_diff_nb_minus_ho"]) for r in rows]
    cov_std = [float(r.get("std_coverage_diff_nb_minus_ho", 0.0)) for r in rows]
    rep_values = [float(r["mean_hyperedge_repeat_reduction"]) for r in rows]
    rep_std = [float(r.get("std_hyperedge_repeat_reduction", 0.0)) for r in rows]

    width = 920
    height = 460
    x0, y0, w, h = 90.0, 70.0, 760.0, 300.0

    x_min, x_max = _min_max(x_values)
    y_min, y_max = _min_max(cov_values + rep_values)

    # Make room around positive-only ranges.
    pad = 0.08 * (y_max - y_min if y_max > y_min else 1.0)
    y_min -= pad
    y_max += pad

    def sx(v: float) -> float:
        return x0 + (v - x_min) * w / (x_max - x_min)

    def sy(v: float) -> float:
        return y0 + h - (v - y_min) * h / (y_max - y_min)

    cov_points = [(sx(x), sy(y)) for x, y in zip(x_values, cov_values)]
    rep_points = [(sx(x), sy(y)) for x, y in zip(x_values, rep_values)]

    parts = []
    parts.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">')
    parts.append(f'<rect width="{width}" height="{height}" fill="white"/>')
    parts.append(_text(width / 2, 30, "Synthetic Overlap-Control Experiment", size=18, anchor="middle", weight="bold"))
    parts.append(_text(width / 2, 50, "NB-HO-RW gains versus pairwise overlap redundancy", size=12, anchor="middle"))

    parts.append(f'<line x1="{x0:.2f}" y1="{y0 + h:.2f}" x2="{x0 + w:.2f}" y2="{y0 + h:.2f}" stroke="#333"/>')
    parts.append(f'<line x1="{x0:.2f}" y1="{y0:.2f}" x2="{x0:.2f}" y2="{y0 + h:.2f}" stroke="#333"/>')
    parts.append(_text(x0 + w / 2, height - 25, "Mean pairwise overlap redundancy", size=12, anchor="middle"))
    parts.append(_text(26, y0 + h / 2, "NB advantage", size=12, anchor="middle"))

    for t in [0.0, 0.25, 0.5, 0.75, 1.0]:
        yv = y_min + (y_max - y_min) * t
        yy = sy(yv)
        parts.append(f'<line x1="{x0:.2f}" y1="{yy:.2f}" x2="{x0 + w:.2f}" y2="{yy:.2f}" stroke="#eeeeee"/>')
        parts.append(_text(x0 - 10, yy + 4, f"{yv:.4f}", size=11, anchor="end"))

    for xv in x_values:
        xx = sx(xv)
        parts.append(f'<line x1="{xx:.2f}" y1="{y0:.2f}" x2="{xx:.2f}" y2="{y0 + h:.2f}" stroke="#f5f5f5"/>')
        parts.append(_text(xx, y0 + h + 18, f"{xv:.3f}", size=11, anchor="middle"))

    parts.append(_polyline(cov_points, "#d62728", width=2))
    parts.append(_polyline(rep_points, "#1f77b4", width=2))

    for x, y, s in zip(x_values, cov_values, cov_std):
        xx = sx(x)
        parts.append(_error_bar(xx, sy(y - s), sy(y + s), "#d62728"))
        parts.append(_circle(xx, sy(y), 4, "#d62728"))

    for x, y, s in zip(x_values, rep_values, rep_std):
        xx = sx(x)
        parts.append(_error_bar(xx, sy(y - s), sy(y + s), "#1f77b4"))
        parts.append(_circle(xx, sy(y), 4, "#1f77b4"))

    legend_y = 24
    parts.append('<line x1="565" y1="24" x2="605" y2="24" stroke="#d62728" stroke-width="3"/>')
    parts.append(_text(614, 28, "Coverage gain", size=12))
    parts.append('<line x1="705" y1="24" x2="745" y2="24" stroke="#1f77b4" stroke-width="3"/>')
    parts.append(_text(754, 28, "Repeat reduction", size=12))

    parts.append("</svg>")

    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, filename)
    with open(out_path, mode="w", encoding="utf-8") as f:
        f.write("\n".join(parts))
    return out_path


def save_synthetic_accuracy_svg(
    summary_csv: str,
    filename: str = "synthetic_overlap_acc_gain.svg",
    output_dir: str = FIGURES_DIR,
):
    rows = read_generic_csv(summary_csv)
    rows.sort(key=lambda x: float(x["mean_pairwise_overlap_redundancy"]))

    x_values = [float(r["mean_pairwise_overlap_redundancy"]) for r in rows]
    acc_values = [float(r["mean_acc_diff_nb_minus_ho"]) for r in rows]
    acc_std = [float(r.get("std_acc_diff_nb_minus_ho", 0.0)) for r in rows]
    sig_frac = [float(r.get("mean_acc_sig_fraction", 0.0)) for r in rows]

    width = 920
    height = 460
    x0, y0, w, h = 90.0, 70.0, 760.0, 300.0

    y_values = acc_values + [a - s for a, s in zip(acc_values, acc_std)] + [a + s for a, s in zip(acc_values, acc_std)] + [0.0]
    x_min, x_max = _min_max(x_values)
    y_min, y_max = _min_max(y_values)
    pad = 0.1 * (y_max - y_min if y_max > y_min else 1.0)
    y_min -= pad
    y_max += pad

    def sx(v: float) -> float:
        return x0 + (v - x_min) * w / (x_max - x_min)

    def sy(v: float) -> float:
        return y0 + h - (v - y_min) * h / (y_max - y_min)

    points = [(sx(x), sy(y)) for x, y in zip(x_values, acc_values)]

    parts = []
    parts.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">')
    parts.append(f'<rect width="{width}" height="{height}" fill="white"/>')
    parts.append(_text(width / 2, 30, "Synthetic Overlap-Control Experiment", size=18, anchor="middle", weight="bold"))
    parts.append(_text(width / 2, 50, "Acc@K gain of NB-HO-RW versus pairwise overlap redundancy", size=12, anchor="middle"))

    parts.append(f'<line x1="{x0:.2f}" y1="{y0 + h:.2f}" x2="{x0 + w:.2f}" y2="{y0 + h:.2f}" stroke="#333"/>')
    parts.append(f'<line x1="{x0:.2f}" y1="{y0:.2f}" x2="{x0:.2f}" y2="{y0 + h:.2f}" stroke="#333"/>')
    parts.append(_text(x0 + w / 2, height - 25, "Mean pairwise overlap redundancy", size=12, anchor="middle"))
    parts.append(_text(26, y0 + h / 2, "Mean Acc@K gain (NB - HO)", size=12, anchor="middle"))

    zero_y = sy(0.0)
    parts.append(f'<line x1="{x0:.2f}" y1="{zero_y:.2f}" x2="{x0 + w:.2f}" y2="{zero_y:.2f}" stroke="#bbbbbb" stroke-dasharray="6,4"/>')

    for t in [0.0, 0.25, 0.5, 0.75, 1.0]:
        yv = y_min + (y_max - y_min) * t
        yy = sy(yv)
        parts.append(f'<line x1="{x0:.2f}" y1="{yy:.2f}" x2="{x0 + w:.2f}" y2="{yy:.2f}" stroke="#eeeeee"/>')
        parts.append(_text(x0 - 10, yy + 4, f"{yv:.4f}", size=11, anchor="end"))

    for xv in x_values:
        xx = sx(xv)
        parts.append(f'<line x1="{xx:.2f}" y1="{y0:.2f}" x2="{xx:.2f}" y2="{y0 + h:.2f}" stroke="#f5f5f5"/>')
        parts.append(_text(xx, y0 + h + 18, f"{xv:.3f}", size=11, anchor="middle"))

    parts.append(_polyline(points, "#2ca02c", width=2))

    for x, y, s, p in zip(x_values, acc_values, acc_std, sig_frac):
        xx = sx(x)
        parts.append(_error_bar(xx, sy(y - s), sy(y + s), "#2ca02c"))
        parts.append(_circle(xx, sy(y), 4, "#2ca02c"))
        parts.append(_text(xx, sy(y) - 12, f"sig={p:.2f}", size=10, anchor="middle"))

    parts.append('<line x1="610" y1="24" x2="650" y2="24" stroke="#2ca02c" stroke-width="3"/>')
    parts.append(_text(660, 28, "Acc@K gain", size=12))
    parts.append(_text(770, 28, "labels: significant-budget fraction", size=11))

    parts.append("</svg>")

    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, filename)
    with open(out_path, mode="w", encoding="utf-8") as f:
        f.write("\n".join(parts))
    return out_path


def save_synthetic_combined_svg(
    summary_csv: str,
    filename: str = "synthetic_overlap_combined.svg",
    output_dir: str = FIGURES_DIR,
):
    rows = read_generic_csv(summary_csv)
    rows.sort(key=lambda x: float(x["mean_pairwise_overlap_redundancy"]))

    x_values = [float(r["mean_pairwise_overlap_redundancy"]) for r in rows]
    cov_values = [float(r["mean_coverage_diff_nb_minus_ho"]) for r in rows]
    cov_std = [float(r.get("std_coverage_diff_nb_minus_ho", 0.0)) for r in rows]
    rep_values = [float(r["mean_hyperedge_repeat_reduction"]) for r in rows]
    rep_std = [float(r.get("std_hyperedge_repeat_reduction", 0.0)) for r in rows]
    acc_values = [float(r["mean_acc_diff_nb_minus_ho"]) for r in rows]
    acc_std = [float(r.get("std_acc_diff_nb_minus_ho", 0.0)) for r in rows]
    sig_frac = [float(r.get("mean_acc_sig_fraction", 0.0)) for r in rows]

    width = 1240
    height = 500
    parts: List[str] = []
    parts.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">')
    parts.append(f'<rect width="{width}" height="{height}" fill="white"/>')
    parts.append(_text(width / 2, 30, "Synthetic Overlap-Control Validation", size=20, anchor="middle", weight="bold"))
    parts.append(_text(width / 2, 52, "Controlled hyperedge-overlap experiments for NB-HO-RW", size=12, anchor="middle"))

    # Left panel: exploration gains
    left_x0, y0, panel_w, panel_h = 80.0, 90.0, 500.0, 320.0
    left_sy_values = cov_values + rep_values + [c - s for c, s in zip(cov_values, cov_std)] + [c + s for c, s in zip(cov_values, cov_std)] + [r - s for r, s in zip(rep_values, rep_std)] + [r + s for r, s in zip(rep_values, rep_std)]
    sx_left, sy_left = _synthetic_panel_axes(
        parts, left_x0, y0, panel_w, panel_h, x_values, left_sy_values,
        "Mean pairwise overlap redundancy", "NB advantage", "Exploration-side gains", zero_line=False
    )
    cov_points = [(sx_left(x), sy_left(y)) for x, y in zip(x_values, cov_values)]
    rep_points = [(sx_left(x), sy_left(y)) for x, y in zip(x_values, rep_values)]
    parts.append(_polyline(cov_points, "#d62728", width=2))
    parts.append(_polyline(rep_points, "#1f77b4", width=2))
    for x, y, s in zip(x_values, cov_values, cov_std):
        xx = sx_left(x)
        parts.append(_error_bar(xx, sy_left(y - s), sy_left(y + s), "#d62728"))
        parts.append(_circle(xx, sy_left(y), 4, "#d62728"))
    for x, y, s in zip(x_values, rep_values, rep_std):
        xx = sx_left(x)
        parts.append(_error_bar(xx, sy_left(y - s), sy_left(y + s), "#1f77b4"))
        parts.append(_circle(xx, sy_left(y), 4, "#1f77b4"))
    parts.append('<line x1="180" y1="430" x2="220" y2="430" stroke="#d62728" stroke-width="3"/>')
    parts.append(_text(230, 434, "Coverage gain", size=12))
    parts.append('<line x1="350" y1="430" x2="390" y2="430" stroke="#1f77b4" stroke-width="3"/>')
    parts.append(_text(400, 434, "Repeat reduction", size=12))

    # Right panel: accuracy gains
    right_x0 = 660.0
    right_sy_values = acc_values + [a - s for a, s in zip(acc_values, acc_std)] + [a + s for a, s in zip(acc_values, acc_std)] + [0.0]
    sx_right, sy_right = _synthetic_panel_axes(
        parts, right_x0, y0, panel_w, panel_h, x_values, right_sy_values,
        "Mean pairwise overlap redundancy", "Mean Acc@K gain (NB - HO)", "Recognition-side gains", zero_line=True
    )
    acc_points = [(sx_right(x), sy_right(y)) for x, y in zip(x_values, acc_values)]
    parts.append(_polyline(acc_points, "#2ca02c", width=2))
    for x, y, s, p in zip(x_values, acc_values, acc_std, sig_frac):
        xx = sx_right(x)
        parts.append(_error_bar(xx, sy_right(y - s), sy_right(y + s), "#2ca02c"))
        parts.append(_circle(xx, sy_right(y), 4, "#2ca02c"))
        parts.append(_text(xx, sy_right(y) - 12, f"sig={p:.2f}", size=10, anchor="middle"))
    parts.append('<line x1="760" y1="430" x2="800" y2="430" stroke="#2ca02c" stroke-width="3"/>')
    parts.append(_text(810, 434, "Acc@K gain", size=12))
    parts.append(_text(930, 434, "labels: significant-budget fraction", size=11))

    parts.append("</svg>")

    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, filename)
    with open(out_path, mode="w", encoding="utf-8") as f:
        f.write("\n".join(parts))
    return out_path


def save_structure_effect_svg(
    corr_csv: str,
    reg_csv: str,
    filename: str = "structure_effect_quantitative.svg",
    output_dir: str = FIGURES_DIR,
):
    corr_rows = read_generic_csv(corr_csv)
    reg_rows = read_generic_csv(reg_csv)
    targets = ["coverage_gain", "repeat_gain", "acc_gain", "strict_hyperedge_diff"]
    target_labels = {
        "coverage_gain": "Coverage",
        "repeat_gain": "Repeat",
        "acc_gain": "Acc@K",
        "strict_hyperedge_diff": "Strict cost",
    }

    best_corr = []
    for target in targets:
        rows = [row for row in corr_rows if row["target"] == target]
        if len(rows) == 0:
            continue
        row = max(rows, key=lambda r: abs(float(r["spearman"])))
        best_corr.append(row)

    best_reg = []
    for target in targets:
        rows = [row for row in reg_rows if row["target"] == target]
        if len(rows) == 0:
            continue
        row = max(rows, key=lambda r: abs(float(r["std_coef"])))
        best_reg.append(row)

    width = 1240
    height = 500
    parts: List[str] = []
    parts.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">')
    parts.append(f'<rect width="{width}" height="{height}" fill="white"/>')
    parts.append(_text(width / 2, 30, "Quantitative Structure-Effect Analysis", size=20, anchor="middle", weight="bold"))
    parts.append(_text(width / 2, 52, "Top correlation features and top regression drivers for NB-HO-RW gains", size=12, anchor="middle"))

    def draw_bar_panel(x0: float, y0: float, w: float, h: float, rows: List[Dict[str, float]], value_key: str, title: str):
        vals = [float(r[value_key]) for r in rows]
        vmax = max(0.1, max(abs(v) for v in vals) * 1.15)
        left = x0 + 110
        bar_w = w - 160
        gap = h / max(1, len(rows))
        zero_x = left + bar_w / 2

        parts.append(f'<rect x="{x0:.2f}" y="{y0:.2f}" width="{w:.2f}" height="{h:.2f}" fill="white" stroke="#dddddd"/>')
        parts.append(_text(x0 + w / 2, y0 - 12, title, size=13, anchor="middle", weight="bold"))
        parts.append(f'<line x1="{zero_x:.2f}" y1="{y0 + 16:.2f}" x2="{zero_x:.2f}" y2="{y0 + h - 16:.2f}" stroke="#bbbbbb" stroke-dasharray="6,4"/>')
        parts.append(_text(left, y0 + h + 22, f"-{vmax:.2f}", size=10, anchor="start"))
        parts.append(_text(zero_x, y0 + h + 22, "0", size=10, anchor="middle"))
        parts.append(_text(left + bar_w, y0 + h + 22, f"{vmax:.2f}", size=10, anchor="end"))

        colors = ["#d62728", "#1f77b4", "#2ca02c", "#9467bd"]
        for i, row in enumerate(rows):
            yy = y0 + gap * (i + 0.5)
            val = float(row[value_key])
            feature = str(row["feature"])
            scope = str(row.get("scope", ""))
            label = f"{target_labels.get(str(row['target']), str(row['target']))}: {feature}"
            if scope == "synthetic-overlap-model" or scope == "synthetic-only":
                label += " (syn)"
            parts.append(_text(x0 + 8, yy + 4, label, size=11))
            x_end = zero_x + (val / vmax) * (bar_w / 2)
            x_start = min(zero_x, x_end)
            rect_w = abs(x_end - zero_x)
            parts.append(f'<rect x="{x_start:.2f}" y="{yy - 9:.2f}" width="{rect_w:.2f}" height="18" fill="{colors[i % len(colors)]}" opacity="0.85"/>')
            extra = ""
            if "r2" in row:
                extra = f", R2={float(row['r2']):.2f}"
            parts.append(_text(x_end + (8 if val >= 0 else -8), yy + 4, f"{val:.2f}{extra}", size=10, anchor=("start" if val >= 0 else "end")))

    draw_bar_panel(60, 100, 530, 320, best_corr, "spearman", "Top Spearman correlations")
    draw_bar_panel(650, 100, 530, 320, best_reg, "std_coef", "Top regression coefficients")

    parts.append(_text(120, 458, "syn = synthetic-overlap model / synthetic-only correlation", size=10))
    parts.append("</svg>")

    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, filename)
    with open(out_path, mode="w", encoding="utf-8") as f:
        f.write("\n".join(parts))
    return out_path


def generate_figures_for_datasets(datasets: List[str], output_dir: str = FIGURES_DIR, prefix: str = ""):
    outputs = []
    pfx = f"{prefix}_" if prefix else ""
    outputs.append(
        save_metric_svg(
            datasets,
            "acc_horw",
            "acc_nbhorw",
            "Acc@K vs Sampling Budget",
            f"{pfx}acc_at_k.svg",
            output_dir=output_dir,
        )
    )
    outputs.append(
        save_metric_svg(
            datasets,
            "coverage_horw",
            "coverage_nbhorw",
            "Coverage vs Sampling Budget",
            f"{pfx}coverage.svg",
            output_dir=output_dir,
        )
    )
    outputs.append(
        save_metric_svg(
            datasets,
            "hyperedge_repeat_horw",
            "hyperedge_repeat_nbhorw",
            "Hyperedge Repeat Ratio vs Sampling Budget",
            f"{pfx}hyperedge_repeat_ratio.svg",
            output_dir=output_dir,
        )
    )
    outputs.append(
        save_metric_svg(
            datasets,
            "query_hyperedges_horw_strict",
            "query_hyperedges_nbhorw_strict",
            "Strict Hyperedge Query Cost vs Sampling Budget",
            f"{pfx}query_hyperedges_strict.svg",
            output_dir=output_dir,
        )
    )
    return outputs


def main():
    datasets = ["dblp", "amazon"]
    outputs = generate_figures_for_datasets(datasets, output_dir=FIGURES_DIR)

    print("Generated figures:")
    for p in outputs:
        print(p)


if __name__ == "__main__":
    main()
