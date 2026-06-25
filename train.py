import os
import json
import torch
import torch.nn.functional as F
import torch.optim as optim
from tqdm import tqdm
from datasets.build_dataset import build_dataset
from utils.losses import build_loss
from models.build_model import build_model
from utils.configs import Parser
from math import cos, pi
import sys


def checkpoint(model, optimizer, iter_num, save_path, is_final=False):
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    state = {'iter_num': iter_num, 'model_state_dict': model.state_dict(),
             'optimizer_state_dict': optimizer.state_dict()}
    file_path = None
    if is_final:
        file_path = os.path.join(save_path, "model_iters_final.pth")
    elif iter_num > 0 and iter_num % 10000 == 0:
        file_path = os.path.join(save_path, f"model_iters_{iter_num}.pth")
    if file_path:
        torch.save(state, file_path)
        print(f"Archival checkpoint saved to {file_path}")
    latest_path = os.path.join(save_path, 'latest.pth')
    torch.save(state, latest_path)


class CosineRestartLr:
    def __init__(self, base_lr, periods, restart_weights=[1], min_lr=1e-7, min_lr_ratio=None):
        self.periods, self.min_lr, self.min_lr_ratio, self.restart_weights = periods, min_lr, min_lr_ratio, restart_weights
        self.cumulative_periods = [sum(self.periods[0:i + 1]) for i in range(len(self.periods))]

    def annealing_cos(self, start, end, factor, weight=1.):
        return end + 0.5 * weight * (start - end) * (cos(pi * factor) + 1)

    def get_position_from_periods(self, iteration, cumulative_periods):
        for i, period in enumerate(cumulative_periods):
            if iteration < period: return i
        raise ValueError(f'Current iteration {iteration} exceeds cumulative_periods {cumulative_periods}')

    def get_lr(self, iter_num, base_lr):
        idx = self.get_position_from_periods(iter_num, self.cumulative_periods)
        current_weight, nearest_restart, current_periods = self.restart_weights[idx], 0 if idx == 0 else \
        self.cumulative_periods[idx - 1], self.periods[idx]
        alpha = min((iter_num - nearest_restart) / current_periods, 1)
        return self.annealing_cos(base_lr, self.min_lr, alpha, current_weight)

    def _set_lr(self, optimizer, lr_groups):
        for param_group, lr in zip(optimizer.param_groups, lr_groups): param_group['lr'] = lr

    def get_regular_lr(self, iter_num):
        return [self.get_lr(iter_num, _base_lr) for _base_lr in self.base_lr]

    def set_init_lr(self, optimizer):
        for group in optimizer.param_groups: group.setdefault('initial_lr', group['lr'])
        self.base_lr = [group['initial_lr'] for group in optimizer.param_groups]


def train():
    argp = Parser()
    arg = argp.parser.parse_args()
    arg_dict = vars(arg)
    if hasattr(arg, 'arg_file') and arg.arg_file is not None:
        with open(arg.arg_file, 'rt') as f: arg_dict.update(json.load(f))

    save_path = arg_dict['save_path']

    if not os.path.exists(save_path):os.makedirs(save_path)
    with open(os.path.join(arg_dict['save_path'], 'arg.json'), 'wt') as f:
        json.dump(arg_dict, f, indent=4)

    arg_dict['ann_file'] = arg_dict['ann_file_train']
    arg_dict['test_mode'] = False
    dataset = build_dataset(arg_dict)
    model = build_model(arg_dict)
    device = torch.device("cuda" if not arg_dict['cpu'] and torch.cuda.is_available() else "cpu")
    model = model.to(device)
    criterion = build_loss(arg_dict)
    optimizer = optim.AdamW(model.parameters(), lr=arg_dict['lr'], betas=(0.9, 0.999),
                            weight_decay=arg_dict['weight_decay'])
    cosine_lr = CosineRestartLr(arg_dict['lr'], [arg_dict['max_iters']], [1], 1e-7)
    cosine_lr.set_init_lr(optimizer)

    start_iter = 0
    latest_checkpoint_path = os.path.join(save_path, 'latest.pth')

    if os.path.exists(latest_checkpoint_path):
        print(f"Found latest checkpoint at: {latest_checkpoint_path}")
        checkpoint_data = torch.load(latest_checkpoint_path, map_location=device)
        if 'iter_num' in checkpoint_data: start_iter = checkpoint_data['iter_num']
        if 'model_state_dict' in checkpoint_data: model.load_state_dict(checkpoint_data['model_state_dict'])
        if 'optimizer_state_dict' in checkpoint_data: optimizer.load_state_dict(checkpoint_data['optimizer_state_dict'])
        print(f"Successfully resumed training from iteration {start_iter}.")
    else:
        print("Starting training from scratch.")

    iter_num = start_iter
    print_freq = 100
    save_freq = 10000

    model.train()
    data_iter = iter(dataset)

    while iter_num < arg_dict['max_iters']:
        epoch_loss = 0
        pbar = tqdm(total=print_freq, desc=f"Iter {iter_num}-{iter_num + print_freq}/{arg_dict['max_iters']}")

        for i in range(print_freq):
            if iter_num >= arg_dict['max_iters']:
                break
            try:
                feature, label, _ = next(data_iter)
            except StopIteration:
                data_iter = iter(dataset)
                feature, label, _ = next(data_iter)

            input, target = feature.to(device), label.to(device)
            regular_lr = cosine_lr.get_regular_lr(iter_num)
            cosine_lr._set_lr(optimizer, regular_lr)

            # --- START OF MODIFICATION ---
            predictions = model(input)
            optimizer.zero_grad()

            if not isinstance(predictions, (list, tuple)):
                predictions = [predictions]

            total_loss = None
            for i, pred in enumerate(predictions):
                downsampled_target = F.interpolate(target, size=pred.shape[2:], mode='bilinear', align_corners=False)
                loss_i = criterion(pred, downsampled_target)
                weight = 1 / (2 ** i)
                if total_loss is None:
                    total_loss = loss_i * weight
                else:
                    total_loss += loss_i * weight

            total_loss.backward()
            optimizer.step()
            epoch_loss += total_loss.item()
            pbar.set_postfix(loss=f"{total_loss.item():.4f}")
            # --- END OF MODIFICATION ---

            iter_num += 1
            pbar.update(1)

        pbar.close()

        if pbar.n > 0:
            current_avg_loss = epoch_loss / pbar.n
            current_lr = optimizer.param_groups[0]['lr']
            print(f"Avg Loss (Iters {iter_num - pbar.n}-{iter_num}): {current_avg_loss:.4f} | LR: {current_lr:.6f}")

        if iter_num // save_freq > (iter_num - pbar.n) // save_freq:
            checkpoint(model, optimizer, (iter_num // save_freq) * save_freq, save_path)

    checkpoint(model, optimizer, iter_num, save_path, is_final=True)
    print("\n--- Training Finished ---")


if __name__ == "__main__":
    train()