import logging

import numpy as np
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from dataloaders.data import make_dataset


class DataManager:
    def __init__(self, dataset_name, shuffle, seed, init_cls, increment, args):
        dataset = make_dataset(dataset_name, args)
        self.train_data, self.train_targets = dataset.train_data, dataset.train_targets
        self.test_data, self.test_targets = dataset.test_data, dataset.test_targets
        self.use_path = dataset.use_path
        self.train_transforms = dataset.train_transforms
        self.test_transforms = dataset.test_transforms
        self.common_transforms = dataset.common_transforms

        natural_order = list(range(len(np.unique(self.train_targets))))
        configured_order = args.get("class_order")
        if configured_order is not None:
            class_order = [int(value) for value in configured_order]
            if sorted(class_order) != natural_order:
                raise ValueError("class_order must be a permutation of every dataset class id.")
        elif shuffle:
            class_order = np.random.default_rng(seed).permutation(natural_order).tolist()
        else:
            class_order = dataset.class_order
        self.class_order = class_order
        self.train_targets = _map_class_order(self.train_targets, class_order)
        self.test_targets = _map_class_order(self.test_targets, class_order)
        logging.info("Class order: %s", _summarize_order(class_order))

        self.increments = [int(init_cls)]
        while sum(self.increments) + int(increment) < len(class_order):
            self.increments.append(int(increment))
        remainder = len(class_order) - sum(self.increments)
        if remainder:
            self.increments.append(remainder)

    @property
    def task_num(self):
        return len(self.increments)

    def get_task_size(self, task):
        return self.increments[task]

    def get_dataset(self, class_indices, source, mode):
        if source == "train":
            data, targets = self.train_data, self.train_targets
        elif source == "test":
            data, targets = self.test_data, self.test_targets
        else:
            raise ValueError(f"Unknown data source: {source}")

        if mode == "train":
            transform = transforms.Compose([*self.train_transforms, *self.common_transforms])
        elif mode == "test":
            transform = transforms.Compose([*self.test_transforms, *self.common_transforms])
        else:
            raise ValueError(f"Unknown transform mode: {mode}")

        selected = np.concatenate([np.where(targets == class_id)[0] for class_id in class_indices])
        return ImageDataset(data[selected], targets[selected], transform, self.use_path)


class ImageDataset(Dataset):
    def __init__(self, images, labels, transform, use_path):
        if len(images) != len(labels):
            raise ValueError("Image and label counts differ.")
        self.images = images
        self.labels = labels
        self.transform = transform
        self.use_path = use_path

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        if self.use_path:
            with open(self.images[index], "rb") as handle:
                image = Image.open(handle).convert("RGB")
        else:
            image = Image.fromarray(self.images[index])
        return index, self.transform(image), int(self.labels[index])


def _map_class_order(targets, order):
    inverse = np.empty(len(order), dtype=np.int64)
    inverse[np.asarray(order, dtype=np.int64)] = np.arange(len(order), dtype=np.int64)
    return inverse[np.asarray(targets, dtype=np.int64)]


def _summarize_order(order):
    if len(order) <= 10:
        return ", ".join(map(str, order))
    return ", ".join(map(str, order[:5])) + ", ..., " + ", ".join(map(str, order[-5:]))
