from __future__ import print_function
import os, sys, json, numpy as np, torch
from tqdm import tqdm
from inspect import getfullargspec
from datasets.build_dataset import build_dataset
from utils.metrics import build_metric, build_roc_prc_metric, mkdir_or_exist, confusion_matrix_metric
from models.build_model import build_model
from utils.configs import Parser


# --- MODIFICATION START: Replaced with the more detailed V2 load_from function ---
def load_from(model, pretrained_path):
    """
    Loads model weights from a specified path.
    - Supports checkpoints that are a full state_dict or a dict containing 'state_dict'/'model_state_dict'/'model'.
    - Automatically removes the 'module.' prefix if present and uses strict=False to skip mismatched layers.

    Args:
    - model: The nn.Module instance to load weights into.
    - pretrained_path: The path to the weight file, typically arg_dict['pretrained'].
    """
    if not pretrained_path or not os.path.isfile(pretrained_path):
        print(f"[load_from] Invalid or missing pretrained path: {pretrained_path}. Using random weights.")
        return

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    checkpoint = torch.load(pretrained_path, map_location=device)

    # Support multiple checkpoint formats
    if isinstance(checkpoint, dict):
        if 'state_dict' in checkpoint:
            raw_state = checkpoint['state_dict']
        elif 'model_state_dict' in checkpoint:
            raw_state = checkpoint['model_state_dict']
        elif 'model' in checkpoint:
            raw_state = checkpoint['model']
        else:
            raw_state = checkpoint
    elif isinstance(checkpoint, torch.nn.Module):
        raw_state = checkpoint.state_dict()
    else:
        raise RuntimeError(f"Could not recognize checkpoint format: {type(checkpoint)}")

    # Clean the 'module.' prefix from keys
    cleaned_state = {k[len('module.'):] if k.startswith('module.') else k: v for k, v in raw_state.items()}

    # Load the weights
    msg = model.load_state_dict(cleaned_state, strict=False)
    print(
        f"[load_from] Loaded from {pretrained_path}. "
        f"Mounted layers: {len(cleaned_state)}; "
        f"Missing keys: {msg.missing_keys or 'None'}; "
        f"Unexpected keys: {msg.unexpected_keys or 'None'}."
    )


# --- MODIFICATION END ---

def test():
    argp = Parser()
    arg = argp.parser.parse_args()
    arg_dict = vars(arg)
    if hasattr(arg, 'arg_file') and arg.arg_file is not None:
        with open(arg.arg_file, 'rt') as f: arg_dict.update(json.load(f))

    arg_dict['ann_file'] = arg_dict['ann_file_test']
    arg_dict['test_mode'] = True

    dataset = build_dataset(arg_dict)
    model = build_model(arg_dict)
    load_from(model, arg_dict.get('pretrained'))

    device = torch.device("cuda" if not arg_dict.get('cpu', False) and torch.cuda.is_available() else "cpu")
    model = model.to(device).eval()

    # --- MODIFICATION START: Refined metric handling ---
    # Define metrics that are averaged per-sample vs. calculated globally
    avg_metric_keys = [m for m in arg_dict['eval_metric'] if m not in ['tpr_metric', 'fpr_metric', 'accuracy_metric']]
    global_metric_keys = [m for m in arg_dict['eval_metric'] if m in ['tpr_metric', 'fpr_metric', 'accuracy_metric']]

    metrics = {k: build_metric(k) for k in avg_metric_keys}
    avg_metrics = {k: 0 for k in avg_metric_keys}

    corr_metrics = ['pearson', 'spearman', 'kendall']
    total_nums = {k: 0 for k in corr_metrics}
    total_TP, total_FP, total_TN, total_FN = 0, 0, 0, 0
    # --- MODIFICATION END ---

    result_save_path = None
    if arg_dict.get('plot_roc', False):
        if not arg_dict.get('save_path'): arg_dict['save_path'] = os.path.dirname(arg_dict['pretrained'])
        model_name = os.path.splitext(os.path.basename(arg_dict['pretrained']))[0]
        result_save_path = os.path.join(arg_dict['save_path'], f"test_results_{model_name}")
        mkdir_or_exist(result_save_path)
        print(f"Predictions for ROC will be saved in: {result_save_path}")
        arg_dict['result_save_path'] = result_save_path

    with torch.no_grad():
        for feature, label, label_path_tuple in tqdm(dataset, desc="Testing"):
            input, target = feature.to(device), label.to(device)
            predictions = model(input)

            prediction_tensor = predictions[0] if isinstance(predictions, (list, tuple)) else predictions

            if result_save_path:
                current_label_path = label_path_tuple[0]
                filename = os.path.basename(current_label_path)
                np.save(os.path.join(result_save_path, filename), prediction_tensor.squeeze().cpu().numpy())

            # --- MODIFICATION START: Simplified metric accumulation loop ---
            # Calculate metrics that are averaged across the dataset
            for metric, metric_func in metrics.items():
                pred_cpu, target_cpu = prediction_tensor.squeeze(1).cpu(), target.cpu()
                if metric in corr_metrics:
                    result, num = metric_func(target_cpu, pred_cpu)
                    avg_metrics[metric] += result
                    total_nums[metric] += num
                else:  # Other averageable metrics like L1, MSE, etc.
                    avg_metrics[metric] += metric_func(target_cpu, pred_cpu)

            # Accumulate confusion matrix components for global metrics
            if global_metric_keys:
                TP, FP, TN, FN = confusion_matrix_metric(target.cpu(), prediction_tensor.squeeze(1).cpu(),
                                                         threshold=arg_dict.get('threshold', 0.1))
                total_TP, total_FP, total_TN, total_FN = total_TP + TP, total_FP + FP, total_TN + TN, total_FN + FN
            # --- MODIFICATION END ---

    print("\n" + "=" * 25 + " Test Results " + "=" * 25)
    # --- MODIFICATION START: Separated printing logic ---
    # First, print all the averaged metrics
    for metric, avg_metric in avg_metrics.items():
        if metric in corr_metrics:
            total_num = total_nums[metric]
            final_val = avg_metric / total_num if total_num > 0 else 0.0
            print(f"===> Avg. {metric}: {final_val:.4f} (calculated on {total_num} valid samples)")
        else:
            final_val = avg_metric / len(dataset)
            print("===> Avg. {}: {:.4f}".format(metric, final_val))

    # Second, calculate and print the global classification metrics
    if global_metric_keys:
        tpr_value = total_TP / (total_TP + total_FN) if (total_TP + total_FN) > 0 else 0.0
        fpr_value = total_FP / (total_FP + total_TN) if (total_FP + total_TN) > 0 else 0.0
        total_samples = total_TP + total_FP + total_TN + total_FN
        accuracy_value = (total_TP + total_TN) / total_samples if total_samples > 0 else 0.0

        if 'tpr_metric' in global_metric_keys: print(f"===> Global TPR (Recall): {tpr_value:.4f}")
        if 'fpr_metric' in global_metric_keys: print(f"===> Global FPR: {fpr_value:.4f}")
        if 'accuracy_metric' in global_metric_keys: print(f"===> Global Accuracy: {accuracy_value:.4f}")
    # --- MODIFICATION END ---
    print("=" * 70)

    if arg_dict.get('plot_roc', False):
        print("\n--- Calculating ROC/PRC ---")
        try:
            roc_metric, _ = build_roc_prc_metric(**arg_dict)
            print("\n===> AUC of ROC: {:.4f}".format(roc_metric))
        except Exception as e:
            print(f"\nAn error occurred during ROC/PRC calculation: {e}")
            import traceback
            traceback.print_exc()

    print(f"\nTESTING FINISHED FOR: {arg_dict.get('pretrained')}")


if __name__ == "__main__":
    test()