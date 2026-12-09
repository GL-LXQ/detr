import warnings
warnings.filterwarnings('ignore')
import argparse
import os
import time

import numpy as np
import torch
from tqdm import tqdm

from ultralytics import RTDETR
from ultralytics.utils.torch_utils import select_device
from ultralytics.nn.tasks import attempt_load_weights

def get_weight_size(path):
    stats = os.stat(path)
    return f'{stats.st_size / 1024 / 1024:.1f}'


def synchronize(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    elif device.type == 'mps':
        torch.mps.synchronize()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--weights', type=str, default='best.pt', help='trained weights path')
    parser.add_argument('--batch', type=int, default=1, help='total batch size for all GPUs')
    parser.add_argument('--imgs', nargs='+', type=int, default=[640, 640], help='[height, width] image sizes')
    parser.add_argument('--device', default='', help='cuda device, i.e. 0 or 0,1,2,3 or cpu')
    parser.add_argument('--warmup', default=200, type=int, help='warmup time')
    parser.add_argument('--testtime', default=1000, type=int, help='test time')
    parser.add_argument('--half', action='store_true', default=False, help='fp16 mode.')
    opt = parser.parse_args()
    
    device = select_device(opt.device, batch=opt.batch)
    
    # Model
    weights = opt.weights
    if weights.endswith('.pt'):
        model = attempt_load_weights(weights=weights, device=device)
        print(f'Loaded {weights}')  # report
    else:
        model = RTDETR(weights).model
    
    model = model.to(device).eval()
    model.fuse()
    example_inputs = torch.randn((opt.batch, 3, *opt.imgs), device=device)
    
    if opt.half:
        model = model.half()
        example_inputs = example_inputs.half()
    
    time_arr = []
    with torch.inference_mode():
        print('begin warmup...')
        for _ in tqdm(range(opt.warmup), desc='warmup....'):
            model(example_inputs)
        synchronize(device)

        print('begin test latency...')
        for _ in tqdm(range(opt.testtime), desc='test latency....'):
            start_time = time.perf_counter()
            model(example_inputs)
            synchronize(device)
            time_arr.append((time.perf_counter() - start_time) / opt.batch)

    std_time = np.std(time_arr)
    infer_time_per_image = np.mean(time_arr)
    
    if weights.endswith('.pt'):
        print(f'model weights:{opt.weights} size:{get_weight_size(opt.weights)}M (bs:{opt.batch})Latency:{infer_time_per_image:.5f}s +- {std_time:.5f}s fps:{1 / infer_time_per_image:.1f}')
    else:
        print(f'model yaml:{opt.weights} (bs:{opt.batch})Latency:{infer_time_per_image:.5f}s +- {std_time:.5f}s fps:{1 / infer_time_per_image:.1f}')
