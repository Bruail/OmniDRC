import argparse
import csv
import os
from pathlib import Path


DEFAULT_TARGETS = [
    # Experiment 3: SS2D ablation variants that were previously copied
    # from fixed-threshold Global TPR.
    ("exp3_bi1d_raster_fwd_bwd", "model_iters_160000"),
    ("exp3_2order_row_column", "model_iters_160000"),

    # Experiment 4: loss-ratio variants.
    ("exp_hybrid_5_1", "model_iters_170000"),
    ("exp_hybrid_1_50", "model_iters_180000"),
]


def get_tpr_at_fpr(csv_path, target_fpr=0.05):
    grouped = {}
    with open(csv_path, "r") as f:
        for line in f:
            parts = line.strip().split(",")
            if len(parts) < 6:
                continue
            try:
                threshold, _, tn, fp, fn, tp = [float(x) for x in parts[:6]]
            except ValueError:
                continue
            if threshold not in grouped:
                grouped[threshold] = {"tn": 0.0, "fp": 0.0, "fn": 0.0, "tp": 0.0}
            grouped[threshold]["tn"] += tn
            grouped[threshold]["fp"] += fp
            grouped[threshold]["fn"] += fn
            grouped[threshold]["tp"] += tp

    if not grouped:
        raise ValueError(f"No valid ROC rows found in {csv_path}")

    valid_points = []
    for threshold, values in grouped.items():
        tpr = values["tp"] / (values["tp"] + values["fn"] + 1e-8)
        fpr = values["fp"] / (values["fp"] + values["tn"] + 1e-8)
        if fpr <= target_fpr:
            valid_points.append((fpr, tpr, threshold))

    if not valid_points:
        return 0.0, 0.0, None

    fpr, tpr, threshold = max(valid_points, key=lambda item: item[0])
    return float(tpr), float(fpr), float(threshold)


def find_csv_for_target(exp_dir, checkpoint_hint=None):
    candidates = sorted(exp_dir.rglob("roc_prc.csv"))
    if not candidates:
        return None, "missing"

    if checkpoint_hint:
        matched = [
            p for p in candidates
            if checkpoint_hint in str(p.parent) or checkpoint_hint in str(p)
        ]
        if matched:
            return matched[-1], "matched_checkpoint"

        # In the current test.py implementation, roc_prc.csv may be saved as
        # exp/test/roc_prc.csv and overwritten by later checkpoints.
        generic = exp_dir / "test" / "roc_prc.csv"
        if generic.exists():
            return generic, "generic_warning"
        return candidates[-1], "unmatched_warning"

    generic = exp_dir / "test" / "roc_prc.csv"
    if generic.exists():
        return generic, "generic"
    return candidates[-1], "latest_found"


def parse_targets(raw_targets):
    if not raw_targets:
        return DEFAULT_TARGETS

    targets = []
    for item in raw_targets:
        if ":" in item:
            exp_name, checkpoint = item.split(":", 1)
            checkpoint = checkpoint or None
        else:
            exp_name, checkpoint = item, None
        targets.append((exp_name, checkpoint))
    return targets


def main():
    parser = argparse.ArgumentParser(
        description="Extract TPR at FPR <= target value from saved roc_prc.csv files."
    )
    parser.add_argument("--work-dir", default="work_dir")
    parser.add_argument("--target-fpr", type=float, default=0.05)
    parser.add_argument(
        "--target",
        action="append",
        help=(
            "Target experiment, optionally with checkpoint hint, e.g. "
            "exp3_2order_row_column:model_iters_160000. "
            "Can be used multiple times. Defaults to the paper experiments to recheck."
        ),
    )
    args = parser.parse_args()

    work_dir = Path(args.work_dir)
    targets = parse_targets(args.target)

    rows = []
    for exp_name, checkpoint_hint in targets:
        exp_dir = work_dir / exp_name
        if not exp_dir.exists():
            rows.append({
                "experiment": exp_name,
                "checkpoint_hint": checkpoint_hint or "",
                "tpr_at_fpr": "MISSING_EXP",
                "real_fpr": "",
                "threshold": "",
                "csv_path": "",
                "note": "experiment directory not found",
            })
            continue

        csv_path, status = find_csv_for_target(exp_dir, checkpoint_hint)
        if csv_path is None:
            rows.append({
                "experiment": exp_name,
                "checkpoint_hint": checkpoint_hint or "",
                "tpr_at_fpr": "NO_CSV",
                "real_fpr": "",
                "threshold": "",
                "csv_path": "",
                "note": "roc_prc.csv not found",
            })
            continue

        try:
            tpr, fpr, threshold = get_tpr_at_fpr(csv_path, args.target_fpr)
            rows.append({
                "experiment": exp_name,
                "checkpoint_hint": checkpoint_hint or "",
                "tpr_at_fpr": f"{tpr:.4f}",
                "real_fpr": f"{fpr:.4f}",
                "threshold": "" if threshold is None else f"{threshold:.4f}",
                "csv_path": str(csv_path),
                "note": status,
            })
        except Exception as exc:
            rows.append({
                "experiment": exp_name,
                "checkpoint_hint": checkpoint_hint or "",
                "tpr_at_fpr": "ERROR",
                "real_fpr": "",
                "threshold": "",
                "csv_path": str(csv_path),
                "note": str(exc),
            })

    headers = ["experiment", "checkpoint_hint", "tpr_at_fpr", "real_fpr", "threshold", "csv_path", "note"]
    widths = {
        header: max(len(header), *(len(str(row.get(header, ""))) for row in rows))
        for header in headers
    }
    print("  ".join(header.ljust(widths[header]) for header in headers))
    print("  ".join("-" * widths[header] for header in headers))
    for row in rows:
        print("  ".join(str(row.get(header, "")).ljust(widths[header]) for header in headers))

    with open("harvest_tpr_at_fpr_results.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)
    print("\nSaved: harvest_tpr_at_fpr_results.csv")

    has_warning = any("warning" in str(row.get("note", "")).lower() for row in rows)
    if has_warning:
        print("\nWARNING:")
        print("Some targets did not have checkpoint-specific roc_prc.csv files.")
        print("If exp/test/roc_prc.csv was overwritten by a later checkpoint, rerun test.py")
        print("for the target checkpoint with --plot_roc before using the extracted TPR.")


if __name__ == "__main__":
    main()
