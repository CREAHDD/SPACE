import logging

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from methods.base import BaseLearner
from models.net_space import SPACENet


class SPACE(BaseLearner):
    def __init__(self, args):
        super().__init__(args)
        self.network = SPACENet(args)
        self.use_diagonal = bool(args.get("space_use_diagonal", True))
        self.use_pairs = bool(args.get("space_use_pairs", True))
        self.pair_selection = str(args.get("space_pair_selection", "gradient_topk"))
        self.pair_lrate = float(args.get("space_pair_lrate", self.lrate))
        self.probe_samples = int(args.get("space_probe_samples", 32))
        self.probe_batch_size = int(args.get("space_probe_batch_size", 8))

    def before_task(self, data_manager):
        super().before_task(data_manager)
        self.network.start_task()

    def finalize_task_update(self):
        self.network.merge_task_update()

    def _train(self, train_loader):
        self.network.to(self.device)
        gradients = self._estimate_probe_gradients(train_loader)
        self.network.configure_pair_support(gradients, self.pair_selection)
        self._freeze_parameters()

        diagonal, pairs, classifier = [], [], []
        current_head = f"classifier_pool.{self.cur_task}."
        for name, parameter in self.network.named_parameters():
            if not parameter.requires_grad:
                continue
            if "_log_scale" in name:
                diagonal.append(parameter)
            elif "_coefficients" in name:
                pairs.append(parameter)
            elif current_head in name:
                classifier.append(parameter)

        groups = []
        if diagonal:
            groups.append({"params": diagonal, "lr": self.lrate, "weight_decay": self.weight_decay})
        if pairs:
            groups.append({"params": pairs, "lr": self.pair_lrate, "weight_decay": self.weight_decay})
        if classifier:
            groups.append({"params": classifier, "lr": self.fc_lrate, "weight_decay": self.weight_decay})
        optimizer, scheduler = self.build_optimizer(groups)

        network = self.network
        if len(self.multiple_gpus) > 1:
            device_ids = [device.index for device in self.multiple_gpus]
            network = nn.DataParallel(network, device_ids=device_ids)

        progress = tqdm(range(self.epochs))
        for epoch in progress:
            network.train()
            total_loss, correct, count = 0.0, 0, 0
            for _, inputs, targets in train_loader:
                inputs = inputs.to(self.device)
                targets = targets.to(self.device) - self.known_classes
                logits = network(inputs)["logits"]
                # Paper Eq. (15): train the current task with cross-entropy.
                loss = F.cross_entropy(logits, targets)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                total_loss += float(loss.item())
                correct += int(logits.argmax(dim=1).eq(targets).sum().item())
                count += int(targets.numel())
                if self.debug:
                    break
            if scheduler is not None:
                scheduler.step()
            progress.set_description(
                f"Task {self.cur_task}, epoch {epoch + 1}/{self.epochs}, "
                f"loss {total_loss / max(len(train_loader), 1):.3f}, acc {100.0 * correct / max(count, 1):.2f}"
            )

    def _freeze_parameters(self):
        for parameter in self.network.parameters():
            parameter.requires_grad_(False)
        for parameter in self.network.classifier_pool[self.cur_task].parameters():
            parameter.requires_grad_(True)
        for module in self.network.space_modules():
            module.k_log_scale.requires_grad_(self.use_diagonal)
            module.v_log_scale.requires_grad_(self.use_diagonal)
            module.k_left_coefficients.requires_grad_(self.use_pairs)
            module.k_right_coefficients.requires_grad_(self.use_pairs)
            module.v_left_coefficients.requires_grad_(self.use_pairs)
            module.v_right_coefficients.requires_grad_(self.use_pairs)

    def _estimate_probe_gradients(self, train_loader):
        self.network.eval()
        self.network.zero_grad(set_to_none=True)
        modules = list(self.network.space_modules())
        gradients = {index: torch.zeros_like(module.qkv.weight, device=self.device) for index, module in enumerate(modules)}
        handles = []
        previous_requires_grad = []
        sample_weight = {"value": 0}

        for index, module in enumerate(modules):
            module.set_probe_mode(True)
            previous_requires_grad.append(module.qkv.weight.requires_grad)
            module.qkv.weight.requires_grad_(True)

            def capture(gradient, block=index):
                gradients[block].add_(gradient.detach(), alpha=float(sample_weight["value"]))

            handles.append(module.qkv.weight.register_hook(capture))

        used = 0
        for _, inputs, targets in train_loader:
            remaining = self.probe_samples - used
            if remaining <= 0:
                break
            inputs = inputs[:remaining].to(self.device)
            targets = targets[:remaining].to(self.device) - self.known_classes
            for start in range(0, int(inputs.size(0)), self.probe_batch_size):
                micro_inputs = inputs[start : start + self.probe_batch_size]
                micro_targets = targets[start : start + self.probe_batch_size]
                sample_weight["value"] = int(micro_inputs.size(0))
                self.network.zero_grad(set_to_none=True)
                loss = F.cross_entropy(self.network(micro_inputs)["logits"], micro_targets)
                loss.backward()
                used += sample_weight["value"]
            if used >= self.probe_samples:
                break

        for handle in handles:
            handle.remove()
        for module, requires_grad in zip(modules, previous_requires_grad):
            module.qkv.weight.requires_grad_(requires_grad)
            module.set_probe_mode(False)
        self.network.zero_grad(set_to_none=True)
        if used == 0:
            raise RuntimeError("The SPACE support probe received no samples.")
        for index in gradients:
            gradients[index] = (gradients[index] / float(used)).detach()
        logging.info("Selected SPACE pair support from %d samples.", used)
        return gradients
