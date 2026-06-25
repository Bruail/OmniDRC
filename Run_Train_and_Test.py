import argparse
import os
import sys

from test import test
from train import train


def run_workflow(task_name, output_dir, mode='all', calculate_roc=False, extra_args=None):
    """Run training and then evaluate available checkpoints."""
    train_save_path = os.path.join(output_dir, 'train')
    test_save_path = os.path.join(output_dir, 'test')
    log_file_name = os.path.join(output_dir, f'{task_name}_workflow.log')
    os.makedirs(train_save_path, exist_ok=True)
    os.makedirs(test_save_path, exist_ok=True)

    extra_args = extra_args or []
    original_stdout = sys.stdout
    original_argv = sys.argv.copy()

    print(f"Starting workflow for task '{task_name}'.")
    print(f"Output directory: {output_dir}")
    print(f"Log file: {log_file_name}")

    with open(log_file_name, 'a', encoding='utf-8') as f:
        sys.stdout = f

        if mode == 'all':
            print("\n" + "=" * 20 + " PHASE 1: TRAINING " + "=" * 20)
            sys.argv = ['', f'--task={task_name}', f'--save_path={train_save_path}'] + extra_args
            print(f"Running training with args: {sys.argv}")
            train()
            sys.argv = original_argv.copy()
            print(f"\n--- TRAINING FINISHED FOR {task_name} ---\n")
            f.flush()

        print("\n" + "=" * 20 + " PHASE 2: TESTING " + "=" * 20)
        model_candidates = [f'model_iters_{i * 10000}.pth' for i in range(1, 21)]
        model_candidates.append('model_iters_final.pth')

        for model_file in model_candidates:
            model_full_path = os.path.join(train_save_path, model_file)
            if not os.path.exists(model_full_path):
                print(f"Checkpoint not found: {model_full_path}; skipping.")
                continue

            sys.argv = [
                '',
                f'--task={task_name}',
                f'--pretrained={model_full_path}',
                f'--save_path={test_save_path}',
            ] + extra_args
            if calculate_roc:
                sys.argv.append('--plot_roc')

            print("\n" + "-" * 50)
            print(f"Testing checkpoint: {model_file}")
            test()
            sys.argv = original_argv.copy()
            print("-" * 50)
            f.flush()

    sys.stdout = original_stdout
    print(f"Workflow finished. See log file: {log_file_name}")


def main():
    parser = argparse.ArgumentParser(description="Run OmniDRC training and checkpoint evaluation.")
    parser.add_argument('--task', default='drc_mamba_unet')
    parser.add_argument('--output-dir', default='work_dir/omnidrc_n28')
    parser.add_argument('--mode', choices=['all', 'test'], default='all')
    parser.add_argument('--plot-roc', action='store_true')
    args, extra_args = parser.parse_known_args()
    run_workflow(args.task, args.output_dir, args.mode, args.plot_roc, extra_args)


if __name__ == '__main__':
    main()
