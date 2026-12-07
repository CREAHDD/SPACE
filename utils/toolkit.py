import logging
import random
import sys
from pathlib import Path

import numpy as np
import torch


def setup_logging(path):
    for handler in logging.root.handlers[:]:
        logging.root.removeHandler(handler)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(filename)s] %(message)s",
        handlers=[logging.FileHandler(Path(path), mode="w"), logging.StreamHandler(sys.stdout)],
    )


def set_device(args):
    devices = []
    for raw in args["device"]:
        value = str(raw).strip().lower()
        if value in {"", "auto"}:
            devices.append(torch.device("cuda:0" if torch.cuda.is_available() else "cpu"))
        elif value in {"cpu", "-1"}:
            devices.append(torch.device("cpu"))
        elif value.startswith("cuda:"):
            devices.append(torch.device(value))
        else:
            devices.append(torch.device(f"cuda:{value}"))
    if len(devices) > 1 and any(device.type != "cuda" for device in devices):
        raise ValueError("Multiple-device execution requires CUDA devices.")
    args["device"] = devices


def set_random(args):
    seed = int(args["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def format_elapsed_time(seconds):
    hours, remainder = divmod(int(seconds), 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours}h {minutes}m {seconds}s"


def accuracy(y_pred, y_true, known_classes, increment):
    y_pred = np.asarray(y_pred).reshape(-1)
    y_true = np.asarray(y_true).reshape(-1)
    if len(y_pred) != len(y_true):
        raise ValueError("Prediction and target counts differ.")
    result = {"total": np.around((y_pred == y_true).mean() * 100.0, decimals=2)}
    for class_id in range(0, int(np.max(y_true)) + 1, increment):
        indices = np.where((y_true >= class_id) & (y_true < class_id + increment))[0]
        key = f"{class_id:02d}-{class_id + increment - 1:02d}"
        result[key] = np.around((y_pred[indices] == y_true[indices]).mean() * 100.0, decimals=2)
    old = np.where(y_true < known_classes)[0]
    new = np.where(y_true >= known_classes)[0]
    result["old"] = 0.0 if len(old) == 0 else np.around((y_pred[old] == y_true[old]).mean() * 100.0, 2)
    result["new"] = np.around((y_pred[new] == y_true[new]).mean() * 100.0, 2)
    return result
