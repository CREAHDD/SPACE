import os
import pickle
from pathlib import Path, PurePosixPath

import numpy as np
from sklearn.model_selection import train_test_split
from torchvision import datasets, transforms
from torchvision.transforms import InterpolationMode


class IncrementalDataset:
    use_path = False
    train_transforms = []
    test_transforms = []
    common_transforms = []
    class_order = None


def resolve_data_path(args):
    configured = str(args.get("data_path", "auto") or "auto")
    if configured.lower() not in {"auto", "default"}:
        return Path(configured).expanduser()

    dataset = str(args["dataset"]).lower()
    environment_keys = {
        "cifar100": "CIFAR100_ROOT",
        "domainnet": "DOMAINNET_ROOT",
        "imagenet-r": "IMAGENET_R_ROOT",
        "imagenet-a": "IMAGENET_A_ROOT",
    }
    specific = os.environ.get(environment_keys[dataset])
    if specific:
        return Path(specific).expanduser()
    root = Path(os.environ.get("SPACE_DATA_ROOT", Path(__file__).resolve().parents[1] / "data"))
    return root / dataset


def _folder_samples(root):
    train_root, test_root = root / "train", root / "test"
    if train_root.is_dir() and test_root.is_dir():
        train = datasets.ImageFolder(str(train_root)).samples
        test = datasets.ImageFolder(str(test_root)).samples
        return train, test

    dataset = datasets.ImageFolder(str(root))
    labels = [target for _, target in dataset.samples]
    train_indices, test_indices = train_test_split(
        np.arange(len(dataset.samples)), test_size=0.2, stratify=labels, random_state=42
    )
    return [dataset.samples[index] for index in train_indices], [dataset.samples[index] for index in test_indices]


class CIFAR100(IncrementalDataset):
    class_order = list(range(100))
    train_transforms = [transforms.RandomResizedCrop(224), transforms.RandomHorizontalFlip()]
    test_transforms = [transforms.Resize(224)]
    common_transforms = [
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.0, 0.0, 0.0), std=(1.0, 1.0, 1.0)),
    ]

    def __init__(self, args):
        root = resolve_data_path(args)
        download = bool(args.get("download", False))
        train = datasets.CIFAR100(str(root), train=True, download=download)
        test = datasets.CIFAR100(str(root), train=False, download=download)
        self.train_data, self.train_targets = train.data, np.asarray(train.targets)
        self.test_data, self.test_targets = test.data, np.asarray(test.targets)


class ImageNetR(IncrementalDataset):
    use_path = True
    class_order = list(range(200))
    train_transforms = [transforms.RandomResizedCrop(224), transforms.RandomHorizontalFlip()]
    test_transforms = [transforms.Resize(256), transforms.CenterCrop(224)]
    common_transforms = [
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.0, 0.0, 0.0), std=(1.0, 1.0, 1.0)),
    ]

    def __init__(self, args):
        train, test = _folder_samples(resolve_data_path(args))
        self.train_data = np.asarray([path for path, _ in train])
        self.train_targets = np.asarray([target for _, target in train])
        self.test_data = np.asarray([path for path, _ in test])
        self.test_targets = np.asarray([target for _, target in test])


class ImageNetA(IncrementalDataset):
    use_path = True
    class_order = list(range(200))
    train_transforms = [
        transforms.RandomResizedCrop(224, scale=(0.05, 1.0), ratio=(0.75, 4.0 / 3.0)),
        transforms.RandomHorizontalFlip(),
    ]
    test_transforms = [
        transforms.Resize(256, interpolation=InterpolationMode.BICUBIC),
        transforms.CenterCrop(224),
    ]
    common_transforms = [transforms.ToTensor()]

    def __init__(self, args):
        train, test = _folder_samples(resolve_data_path(args))
        self.train_data = np.asarray([path for path, _ in train])
        self.train_targets = np.asarray([target for _, target in train])
        self.test_data = np.asarray([path for path, _ in test])
        self.test_targets = np.asarray([target for _, target in test])


class DomainNet(IncrementalDataset):
    use_path = True
    class_order = list(range(345))
    train_transforms = [transforms.RandomResizedCrop(224), transforms.RandomHorizontalFlip()]
    test_transforms = [transforms.Resize(256), transforms.CenterCrop(224)]
    common_transforms = [
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.0, 0.0, 0.0), std=(1.0, 1.0, 1.0)),
    ]

    def __init__(self, args):
        root = resolve_data_path(args)
        split_root = Path(__file__).resolve().parent / "splits"
        train = self._load_split(split_root / "domainnet_train.pkl", root)
        test = self._load_split(split_root / "domainnet_test.pkl", root)
        self.train_data, self.train_targets = train
        self.test_data, self.test_targets = test

    @staticmethod
    def _load_split(path, data_root):
        with open(path, "rb") as handle:
            split = pickle.load(handle)
        resolved = []
        for raw_path in split["data"]:
            candidate = Path(str(raw_path)).expanduser()
            if candidate.is_absolute():
                resolved.append(str(candidate))
                continue
            parts = PurePosixPath(str(raw_path).replace("\\", "/")).parts
            lowered = [part.lower() for part in parts]
            if len(parts) >= 2 and lowered[:2] == ["data", "domainnet"]:
                parts = parts[2:]
            elif parts and lowered[0] == "domainnet":
                parts = parts[1:]
            resolved.append(str(data_root.joinpath(*parts)))
        return np.asarray(resolved), np.asarray(split["targets"])


def make_dataset(name, args):
    datasets_by_name = {
        "cifar100": CIFAR100,
        "domainnet": DomainNet,
        "imagenet-r": ImageNetR,
        "imagenet-a": ImageNetA,
    }
    try:
        return datasets_by_name[str(name).lower()](args)
    except KeyError as error:
        raise ValueError(f"Unsupported dataset: {name}") from error
