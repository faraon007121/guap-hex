import csv, os, time
from dataclasses import asdict


class MetricsLogger:
    def __init__(self, csv_path: str):
        self.csv_path = csv_path
        os.makedirs(os.path.dirname(csv_path), exist_ok=True)
        if not os.path.exists(csv_path):
            with open(csv_path, 'w', newline='') as f:
                w = csv.writer(f)
                w.writerow([
                'ts','epoch','winrate','playout_eff','robust_winrate','perf_drop','transfer_gain',
                'sim_speed','inference_ms','mem_mb','gpu_h_per_epoch','time_to_best','samples','conv_rate','r2c'
                ])


def log(self, **kwargs):
    row = {
        'ts': int(time.time()),
        'epoch': kwargs.get('epoch', -1),
        'winrate': kwargs.get('winrate'),
        'playout_eff': kwargs.get('playout_eff'),
        'robust_winrate': kwargs.get('robust_winrate'),
        'perf_drop': kwargs.get('perf_drop'),
        'transfer_gain': kwargs.get('transfer_gain'),
        'sim_speed': kwargs.get('sim_speed'),
        'inference_ms': kwargs.get('inference_ms'),
        'mem_mb': kwargs.get('mem_mb'),
        'gpu_h_per_epoch': kwargs.get('gpu_h_per_epoch'),
        'time_to_best': kwargs.get('time_to_best'),
        'samples': kwargs.get('samples'),
        'conv_rate': kwargs.get('conv_rate'),
        'r2c': kwargs.get('r2c'), # reward-to-compute
    }
    with open(self.csv_path, 'a', newline='') as f:
        w = csv.writer(f)
        w.writerow([row[k] for k in row])