import torch
import torch.nn as nn

from models.vit_space import SPACEKVAttention, create_space_backbone


class SPACENet(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.image_encoder = create_space_backbone(args)
        self.feature_dim = int(self.image_encoder.num_features)
        self.class_count = int(args["init_cls"])
        self.classifier_pool = nn.ModuleList(
            [nn.Linear(self.feature_dim, self.class_count) for _ in range(int(args["sessions"]))]
        )
        self.current_task = -1

    def space_modules(self):
        for module in self.image_encoder.modules():
            if isinstance(module, SPACEKVAttention):
                yield module

    def start_task(self):
        for module in self.space_modules():
            module.start_task()

    def configure_pair_support(self, gradients, selection):
        for index, module in enumerate(self.space_modules()):
            gradient = gradients.get(index)
            if gradient is None:
                raise RuntimeError(f"Missing K/V probe gradient for attention block {index}.")
            module.select_pair_support(gradient, "k", selection)
            module.select_pair_support(gradient, "v", selection)
            module.reset_task_parameters()

    def merge_task_update(self):
        for module in self.space_modules():
            module.merge_task_update()

    def extract_features(self, images):
        features = self.image_encoder.forward_features(images)
        return features[:, 0] if features.ndim == 3 else features

    def forward(self, images):
        features = self.extract_features(images)
        return {"logits": self.classifier_pool[self.current_task](features), "features": features}

    def interface(self, images):
        features = self.extract_features(images)
        return torch.cat(
            [classifier(features) for classifier in self.classifier_pool[: self.current_task + 1]], dim=1
        )

    def update_fc(self, _number_of_classes):
        self.current_task += 1
