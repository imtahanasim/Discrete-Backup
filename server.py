from flask import Flask, jsonify, send_from_directory, request, abort
from flask_cors import CORS
import os
import glob
import pandas as pd
import yaml
from collections import defaultdict, OrderedDict

app = Flask(__name__)
CORS(app)

BASE_DIR = os.path.dirname(__file__)
CONFIG_PATH = os.path.join(BASE_DIR, "config.yaml")


def load_yaml(path):
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as fh:
            return yaml.safe_load(fh) or {}
    return {}


SETTINGS = load_yaml(CONFIG_PATH)
SUBMISSION_ROOT = SETTINGS.get("submission_root", r"E:/DS Final/Submission_Package")
ANALYSIS_DIR = SETTINGS.get("analysis_output_dir") or os.path.join(SUBMISSION_ROOT, "4.Analysis_Output_Archive")
VISUALS_DIR = SETTINGS.get("executive_visuals_dir") or os.path.join(SUBMISSION_ROOT, "1.Executive_Summary_Visuals")
REPORTS_DIR = SETTINGS.get("reports_dir") or os.path.join(SUBMISSION_ROOT, "2.Final_Report_Documents")
PROJECT_CONFIG = load_yaml(os.path.join(SUBMISSION_ROOT, "config.yaml"))

DEFAULT_THRESHOLD = SETTINGS.get("default_threshold") or (PROJECT_CONFIG.get("thresholds") or [0.65])[0]
FALLBACK_THRESHOLDS = SETTINGS.get("fallback_thresholds") or PROJECT_CONFIG.get("thresholds") or [0.65, 0.70, 0.75]
CITY_NAMES = SETTINGS.get("city_names") or PROJECT_CONFIG.get("city_names") or [
    "Islamabad", "Lahore", "Karachi", "Peshawar", "Quetta",
    "Rawalpindi", "Multan", "Faisalabad", "Sialkot", "Gujranwala",
    "Sargodha", "Bahawalpur", "Sukkur", "Larkana", "Hyderabad",
    "Bannu", "Khuzdar"
]

CATEGORY_LABELS = OrderedDict([
    ("1. Food Staples & Grains", "Food_Staples_Grains"),
    ("2. Meat, Poultry & Dairy", "Meat_Poultry_Dairy"),
    ("3. Oils, Condiments & Sweeteners", "Oils_Condiments_Sweeteners"),
    ("4. Fruits & Vegetables", "Fruits_Vegetables"),
    ("5. Non-Food Essentials", "Non_Food_Essentials"),
    ("6. Utilities & Transport", "Utilities_Transport"),
    ("7. Clothing & Miscellaneous", "Clothing_Miscellaneous"),
])


def slug_for_category(label: str) -> str:
    if label in CATEGORY_LABELS:
        return CATEGORY_LABELS[label]
    sanitized = (
        label.replace("&", "and")
        .replace(",", "")
        .replace(" ", "_")
        .replace("__", "_")
    )
    return sanitized


def parse_period_from_filename(filename: str, slug: str, prefix: str) -> str | None:
    base = os.path.basename(filename)
    expected_prefix = f"{prefix}_{slug}_"
    if not base.startswith(expected_prefix):
        return None
    suffix_idx = base.rfind("_thr")
    if suffix_idx == -1:
        return None
    return base[len(expected_prefix):suffix_idx]


def parse_threshold_from_filename(filename: str) -> float | None:
    base = os.path.basename(filename)
    if "_thr" not in base:
        return None
    try:
        return float(base.split("_thr")[-1].replace(".csv", ""))
    except ValueError:
        return None


def sort_period_key(period: str):
    if "Q" in period:
        year, quarter = period.split("Q")
        return (int(year), int(quarter.strip("HYMqQ ")))
    if "-" in period:
        year, month = period.split("-")
        return (int(year), int(month))
    return (period, 0)


def build_matrix_from_csv(path: str):
    df = pd.read_csv(path)
    n = len(CITY_NAMES)
    matrix = [[0.0] * n for _ in range(n)]
    city_to_idx = {city: idx for idx, city in enumerate(CITY_NAMES)}

    for _, row in df.iterrows():
        src = row.get("Source")
        tgt = row.get("Target")
        weight = row.get("Weight", 0)
        if src in city_to_idx and tgt in city_to_idx:
            i, j = city_to_idx[src], city_to_idx[tgt]
            matrix[i][j] = float(weight)
            matrix[j][i] = float(weight)
    return matrix


def gather_graph_files(slug: str, desired_threshold: float | None):
    graph_dir = os.path.join(ANALYSIS_DIR, "graphs")
    pattern = os.path.join(graph_dir, f"adj_{slug}_*_thr*.csv")
    files = glob.glob(pattern)
    by_period = defaultdict(list)

    for path in files:
        period = parse_period_from_filename(path, slug, "adj")
        threshold = parse_threshold_from_filename(path)
        if period and threshold is not None:
            by_period[period].append((threshold, path))

    if not by_period:
        return {}

    target_threshold = desired_threshold if desired_threshold is not None else DEFAULT_THRESHOLD
    results = {}

    for period, variants in by_period.items():
        chosen = min(variants, key=lambda item: abs(item[0] - target_threshold))
        results[period] = {"path": chosen[1], "threshold": chosen[0]}

    return results


def load_centrality_variant(slug: str, period: str | None, desired_threshold: float | None):
    cent_dir = os.path.join(ANALYSIS_DIR, "centralities")
    pattern = os.path.join(cent_dir, f"centrality_{slug}_*_thr*.csv")
    files = glob.glob(pattern)
    variants = []

    for path in files:
        per = parse_period_from_filename(path, slug, "centrality")
        thr = parse_threshold_from_filename(path)
        if per and thr is not None:
            variants.append((per, thr, path))

    if not variants:
        return None

    if period:
        candidates = [v for v in variants if v[0] == period]
        if not candidates:
            return None
    else:
        variants.sort(key=lambda v: sort_period_key(v[0]))
        candidates = variants

    target_threshold = desired_threshold if desired_threshold is not None else DEFAULT_THRESHOLD
    chosen = min(candidates, key=lambda item: abs(item[1] - target_threshold))
    return {"period": chosen[0], "threshold": chosen[1], "path": chosen[2]}


@app.route("/api/status", methods=["GET"])
def status():
    return jsonify({
        "status": "online",
        "message": "Pakistan Economic Observatory Backend Active",
        "submission_root": SUBMISSION_ROOT,
        "analysis_dir": ANALYSIS_DIR
    })


@app.route("/api/meta", methods=["GET"])
def meta():
    graph_dir = os.path.join(ANALYSIS_DIR, "graphs")
    available_periods = defaultdict(set)

    for label, slug in CATEGORY_LABELS.items():
        pattern = os.path.join(graph_dir, f"adj_{slug}_*_thr*.csv")
        for path in glob.glob(pattern):
            period = parse_period_from_filename(path, slug, "adj")
            if period:
                available_periods[label].add(period)

    sorted_periods = {label: sorted(list(periods), key=sort_period_key) for label, periods in available_periods.items()}

    return jsonify({
        "categories": list(CATEGORY_LABELS.keys()),
        "cities": CITY_NAMES,
        "default_threshold": DEFAULT_THRESHOLD,
        "thresholds": sorted(set(FALLBACK_THRESHOLDS)),
        "available_periods": sorted_periods
    })


@app.route("/api/data/graphs", methods=["GET"])
def get_graphs():
    category_param = request.args.get("category", "1. Food Staples & Grains")
    slug = slug_for_category(category_param)
    threshold_param = request.args.get("threshold")
    threshold_value = float(threshold_param) if threshold_param else DEFAULT_THRESHOLD

    files = gather_graph_files(slug, threshold_value)
    if not files:
        return jsonify({}), 200

    ordered = OrderedDict(
        sorted(files.items(), key=lambda item: sort_period_key(item[0]))
    )

    response = {}
    for period, spec in ordered.items():
        try:
            response[period] = build_matrix_from_csv(spec["path"])
        except Exception as exc:
            print(f"Failed to build matrix for {period}: {exc}")

    return jsonify(response)


@app.route("/api/data/centrality", methods=["GET"])
def get_centrality():
    category_param = request.args.get("category", "1. Food Staples & Grains")
    slug = slug_for_category(category_param)
    period = request.args.get("period")
    threshold_param = request.args.get("threshold")
    threshold_value = float(threshold_param) if threshold_param else DEFAULT_THRESHOLD

    spec = load_centrality_variant(slug, period, threshold_value)
    if spec is None:
        return jsonify({"data": []})

    df = pd.read_csv(spec["path"])
    df.rename(columns=str.lower, inplace=True)
    df.rename(columns={"city": "city"}, inplace=True)
    payload = {
        "period": spec["period"],
        "threshold": spec["threshold"],
        "data": df.to_dict(orient="records")
    }
    return jsonify(payload)


@app.route("/api/data/aggregated", methods=["GET"])
def get_aggregated():
    scheme = request.args.get("scheme", "equal")
    period = request.args.get("period")
    category_param = request.args.get("category")
    slug = slug_for_category(category_param) if category_param else None

    agg_dir = os.path.join(ANALYSIS_DIR, "aggregated")

    if slug and period:
        filename = f"Si_y_c_{scheme}_{slug}_{period}.csv"
    elif period:
        filename = f"Si_y_{scheme}.csv"
    else:
        # Return the latest overall file if present
        filename = f"Si_y_{scheme}.csv"

    path = os.path.join(agg_dir, filename)
    if not os.path.exists(path):
        return jsonify({"data": []})

    df = pd.read_csv(path)
    return jsonify({"data": df.to_dict(orient="records")})


@app.route("/api/visuals/<path:filename>", methods=["GET"])
def get_visual(filename):
    file_path = os.path.join(VISUALS_DIR, filename)
    if not os.path.exists(file_path):
        abort(404)
    return send_from_directory(VISUALS_DIR, filename)


if __name__ == "__main__":
    app.run(port=5000, debug=True)
