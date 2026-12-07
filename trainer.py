import json
import logging
import time
from pathlib import Path

import numpy as np
import torch

from dataloaders.data_manager import DataManager
from utils.factory import get_model
from utils.toolkit import format_elapsed_time, set_device, set_random, setup_logging


def start(args):
    run_dir = Path(args.get("output_dir", "outputs")) / "space" / args["dataset"] / f"t{args['sessions']}" / f"seed{args['seed']}"
    run_dir.mkdir(parents=True, exist_ok=True)
    args["run_dir"] = str(run_dir)
    setup_logging(run_dir / "train.log")
    set_device(args)
    set_random(args)

    logging.info("Configuration: %s", json.dumps(args, default=str, sort_keys=True))
    data_manager = DataManager(
        args["dataset"], args["shuffle"], args["seed"], args["init_cls"], args["increment"], args
    )
    if data_manager.task_num != int(args["sessions"]):
        raise ValueError(
            f"Configuration requests {args['sessions']} sessions but the class split creates {data_manager.task_num}."
        )
    model = get_model(args["method"], args)
    train(data_manager, model, args)


def train(data_manager, model, args):
    curve = []
    grouped_history = []
    task_times = []

    for task in range(data_manager.task_num):
        logging.info("=" * 72)
        model.before_task(data_manager)

        started = time.time()
        model.incremental_train(data_manager)
        train_seconds = time.time() - started
        model.finalize_task_update()

        started = time.time()
        accuracy = model.incremental_test(data_manager)
        eval_seconds = time.time() - started
        model.after_task()

        curve.append(float(accuracy["top1"]))
        grouped_history.append({key: float(value) for key, value in accuracy["grouped"].items()})
        task_times.append({"train_seconds": train_seconds, "eval_seconds": eval_seconds})
        logging.info("Training time: %s", format_elapsed_time(train_seconds))
        logging.info("Evaluation time: %s", format_elapsed_time(eval_seconds))
        logging.info("Accuracy: %s", accuracy["grouped"])
        logging.info("Average-accuracy curve: %s", curve)

        if args.get("save_checkpoint", False):
            checkpoint = Path(args["run_dir"]) / f"task_{task}.pth"
            torch.save(model.network.state_dict(), checkpoint)

    payload = {
        "dataset": args["dataset"],
        "method": "space",
        "seed": int(args["seed"]),
        "sessions": int(args["sessions"]),
        "average_accuracy": float(np.mean(curve)),
        "final_accuracy": float(curve[-1]),
        "accuracy_curve": curve,
        "grouped_accuracy_history": grouped_history,
        "task_times": task_times,
    }
    metrics_path = Path(args["run_dir"]) / "metrics.json"
    metrics_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    logging.info("Metrics saved to %s", metrics_path)
