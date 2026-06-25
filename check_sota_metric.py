import argparse
from utils.metrics import report_tpr_at_fixed_fpr


def main():
    parser = argparse.ArgumentParser(
        description="Report TPR at a fixed FPR from a directory containing roc_prc.csv."
    )
    parser.add_argument(
        "--result-dir",
        required=True,
        help="Directory that contains roc_prc.csv, e.g. work_dir/omnidrc_n28/test.",
    )
    parser.add_argument(
        "--target-fpr",
        type=float,
        default=0.05,
        help="Target false positive rate. Default: 0.05.",
    )
    args = parser.parse_args()
    report_tpr_at_fixed_fpr(args.result_dir, target_fpr=args.target_fpr)


if __name__ == "__main__":
    main()
