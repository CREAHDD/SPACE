import math
from abc import abstractmethod

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from utils.toolkit import accuracy


class BaseLearner:
    def __init__(self, args):
        self.args = args
        self.init_cls = int(args["init_cls"])
        self.increment = int(args["increment"])
        self.epochs = int(args["epochs"])
        self.batch_size = int(args["batch_size"])
        self.lrate = float(args["lrate"])
        self.fc_lrate = float(args.get("fc_lrate", self.lrate))
        self.weight_decay = float(args["weight_decay"])
        self.optimizer = str(args["optimizer"]).lower()
        self.scheduler = str(args["scheduler"]).lower()
        self.num_workers = int(args["num_workers"])
        self.lrate_decay = args.get("lrate_decay")
        self.adam_betas = (float(args.get("adam_beta1", 0.9)), float(args.get("adam_beta2", 0.999)))
        self.debug = bool(args.get("debug", False))
        self.device = args["device"][0]
        self.multiple_gpus = args["device"]
        self.cur_task = -1
        self.known_classes = 0
        self.total_classes = 0

    def build_optimizer(self, parameter_groups):
        groups = []
        for group in parameter_groups:
            params = [parameter for parameter in group["params"] if parameter.requires_grad]
            if params:
                groups.append({**group, "params": params})
        if not groups:
            raise ValueError("No trainable parameters were selected.")

        if self.optimizer == "adam":
            optimizer = optim.Adam(groups, lr=self.lrate, betas=self.adam_betas)
        elif self.optimizer == "adamw":
            optimizer = optim.AdamW(groups, lr=self.lrate)
        elif self.optimizer == "sgd":
            optimizer = optim.SGD(groups, lr=self.lrate, momentum=0.9)
        else:
            raise ValueError(f"Unsupported optimizer: {self.optimizer}")

        if self.scheduler == "constant":
            scheduler = None
        elif self.scheduler == "cosine" and self.lrate_decay is None:
            scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.epochs, eta_min=0.0)
        elif self.scheduler == "cosine":
            minimum = float(self.lrate_decay)

            def cosine_factor(epoch):
                progress = min(epoch, self.epochs) / self.epochs
                return minimum + 0.5 * (1.0 - minimum) * (1.0 + math.cos(math.pi * progress))

            scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=cosine_factor)
        else:
            raise ValueError(f"Unsupported scheduler: {self.scheduler}")
        return optimizer, scheduler

    def before_task(self, data_manager):
        self.cur_task += 1
        self.total_classes = self.known_classes + data_manager.get_task_size(self.cur_task)
        self.network.update_fc(self.total_classes)

    def incremental_train(self, data_manager):
        dataset = data_manager.get_dataset(
            np.arange(self.known_classes, self.total_classes), source="train", mode="train"
        )
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True, num_workers=self.num_workers)
        self._train(loader)

    def incremental_test(self, data_manager):
        dataset = data_manager.get_dataset(np.arange(self.total_classes), source="test", mode="test")
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=False, num_workers=self.num_workers)
        predictions, targets = [], []
        self.network.eval()
        with torch.no_grad():
            for _, inputs, labels in loader:
                logits = self.network.interface(inputs.to(self.device))
                predictions.append(logits.argmax(dim=1).cpu().numpy())
                targets.append(labels.numpy())
        grouped = accuracy(np.concatenate(predictions), np.concatenate(targets), self.known_classes, self.increment)
        return {"grouped": grouped, "top1": grouped["total"]}

    def finalize_task_update(self):
        return None

    def after_task(self):
        self.known_classes = self.total_classes

    @abstractmethod
    def _train(self, train_loader):
        raise NotImplementedError
