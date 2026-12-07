import logging
from pathlib import Path

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F


class SPACEKVAttention(nn.Module):
    """ViT attention with session-local SPACE updates on K and V."""

    def __init__(self, dim, num_heads, qkv_bias, attn_drop, proj_drop, pair_budget):
        super().__init__()
        self.dim = int(dim)
        self.num_heads = int(num_heads)
        self.scale = (self.dim // self.num_heads) ** -0.5
        self.pair_budget = int(pair_budget)

        self.qkv = nn.Linear(self.dim, self.dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(self.dim, self.dim)
        self.proj_drop = nn.Dropout(proj_drop)

        for kind in ("k", "v"):
            self.register_parameter(f"{kind}_log_scale", nn.Parameter(torch.zeros(self.dim)))
            self.register_parameter(f"{kind}_left_coefficients", nn.Parameter(torch.zeros(self.pair_budget)))
            self.register_parameter(f"{kind}_right_coefficients", nn.Parameter(torch.zeros(self.pair_budget)))
            self.register_buffer(f"{kind}_u", torch.empty(0), persistent=False)
            self.register_buffer(f"{kind}_vh", torch.empty(0), persistent=False)
            self.register_buffer(f"{kind}_reference_diagonal", torch.empty(0), persistent=False)
            self.register_buffer(
                f"{kind}_pair_support", torch.empty(0, 2, dtype=torch.long), persistent=False
            )
        self.probe_mode = False

    @classmethod
    def from_timm_attention(cls, attention, pair_budget):
        module = cls(
            dim=attention.qkv.in_features,
            num_heads=attention.num_heads,
            qkv_bias=attention.qkv.bias is not None,
            attn_drop=attention.attn_drop.p,
            proj_drop=attention.proj_drop.p,
            pair_budget=pair_budget,
        )
        module.qkv.load_state_dict(attention.qkv.state_dict())
        module.proj.load_state_dict(attention.proj.state_dict())
        return module

    def _weight_slice(self, kind):
        if kind == "q":
            return self.qkv.weight[: self.dim]
        if kind == "k":
            return self.qkv.weight[self.dim : 2 * self.dim]
        if kind == "v":
            return self.qkv.weight[2 * self.dim :]
        raise ValueError(f"Unknown projection kind: {kind}")

    def _bias_slice(self, kind):
        if self.qkv.bias is None:
            return None
        if kind == "q":
            return self.qkv.bias[: self.dim]
        if kind == "k":
            return self.qkv.bias[self.dim : 2 * self.dim]
        if kind == "v":
            return self.qkv.bias[2 * self.dim :]
        raise ValueError(f"Unknown projection kind: {kind}")

    @torch.no_grad()
    def initialize_fixed_basis(self):
        for kind in ("k", "v"):
            weight = self._weight_slice(kind).detach().float()
            # Paper Eq. (3): keep the pretrained SVD basis fixed.
            u, _, vh = torch.linalg.svd(weight, full_matrices=False)
            setattr(self, f"{kind}_u", u.contiguous())
            setattr(self, f"{kind}_vh", vh.contiguous())
        self.start_task()

    @torch.no_grad()
    def start_task(self):
        if self.k_u.numel() == 0 or self.v_u.numel() == 0:
            self.initialize_fixed_basis()
            return
        for kind in ("k", "v"):
            weight = self._weight_slice(kind).detach().float()
            u = getattr(self, f"{kind}_u").to(weight.device)
            vh = getattr(self, f"{kind}_vh").to(weight.device)
            # Paper Eq. (4): keep the current diagonal coordinates.
            projected = u.transpose(0, 1) @ weight @ vh.transpose(0, 1)
            setattr(self, f"{kind}_reference_diagonal", torch.diagonal(projected).contiguous())
            setattr(
                self,
                f"{kind}_pair_support",
                torch.empty(0, 2, dtype=torch.long, device=weight.device),
            )
        self.reset_task_parameters()

    @torch.no_grad()
    def reset_task_parameters(self):
        for kind in ("k", "v"):
            getattr(self, f"{kind}_log_scale").zero_()
            getattr(self, f"{kind}_left_coefficients").zero_()
            getattr(self, f"{kind}_right_coefficients").zero_()

    def set_probe_mode(self, enabled):
        self.probe_mode = bool(enabled)

    @staticmethod
    def _gradient_slice(gradient, kind, dim):
        if kind == "k":
            return gradient[dim : 2 * dim]
        if kind == "v":
            return gradient[2 * dim :]
        raise ValueError(f"Unknown projection kind: {kind}")

    @torch.no_grad()
    def select_pair_support(self, gradient, kind, selection="gradient_topk"):
        if self.pair_budget <= 0:
            pairs = torch.empty(0, 2, dtype=torch.long, device=self.qkv.weight.device)
            setattr(self, f"{kind}_pair_support", pairs)
            return

        weight = self._weight_slice(kind)
        u = getattr(self, f"{kind}_u").to(weight.device, torch.float32)
        vh = getattr(self, f"{kind}_vh").to(weight.device, torch.float32)
        diagonal = getattr(self, f"{kind}_reference_diagonal").to(weight.device, torch.float32)
        gradient_slice = self._gradient_slice(gradient.to(weight.device), kind, self.dim).float()
        # Paper Eq. (12): express the probe gradient in the fixed basis.
        coordinate_gradient = u.transpose(0, 1) @ gradient_slice @ vh.transpose(0, 1)

        rows, cols = torch.triu_indices(self.dim, self.dim, offset=1, device=weight.device)
        d_i, d_j = diagonal[rows], diagonal[cols]
        h_ij, h_ji = coordinate_gradient[rows, cols], coordinate_gradient[cols, rows]
        left_gradient = -d_j * h_ij + d_i * h_ji
        right_gradient = d_i * h_ij - d_j * h_ji
        # Paper Eq. (13): score both tangent directions for each rank pair.
        scores = left_gradient.square() + right_gradient.square()
        finite = torch.nonzero(torch.isfinite(scores), as_tuple=False).flatten()
        count = min(self.pair_budget, int(finite.numel()))

        mode = str(selection).lower()
        if mode == "random":
            chosen = finite[torch.randperm(int(finite.numel()), device=finite.device)[:count]]
        elif mode == "gradient_topk":
            chosen = finite[torch.topk(scores[finite], k=count, largest=True).indices]
        else:
            raise ValueError(f"Unsupported SPACE pair selection: {selection!r}")
        setattr(self, f"{kind}_pair_support", torch.stack((rows[chosen], cols[chosen]), dim=1))

    @staticmethod
    def _tangent_entries(pairs, diagonal, left, right):
        if pairs.numel() == 0:
            empty_index = torch.empty(0, dtype=torch.long, device=diagonal.device)
            return empty_index, empty_index, diagonal.new_empty(0)
        rows, cols = pairs[:, 0], pairs[:, 1]
        d_i, d_j = diagonal[rows], diagonal[cols]
        # Paper Eqs. (10)-(11): form both tangent directions.
        forward = d_j * left - d_i * right
        reverse = -d_i * left + d_j * right
        return torch.cat((rows, cols)), torch.cat((cols, rows)), torch.cat((forward, reverse))

    def adapted_weight(self, kind):
        base = self._weight_slice(kind)
        u = getattr(self, f"{kind}_u").to(base.device, base.dtype)
        vh = getattr(self, f"{kind}_vh").to(base.device, base.dtype)
        reference = getattr(self, f"{kind}_reference_diagonal").to(base.device, base.dtype)
        log_scale = getattr(self, f"{kind}_log_scale")
        # Paper Eq. (6): modulate the diagonal multiplicatively.
        diagonal = reference * torch.exp(log_scale)

        # Paper Eq. (7): form the diagonal part of the core update.
        delta_rows = (diagonal - reference).unsqueeze(1) * vh
        pairs = getattr(self, f"{kind}_pair_support").to(base.device)
        count = min(int(pairs.shape[0]), self.pair_budget)
        if count > 0:
            pairs = pairs[:count]
            left = getattr(self, f"{kind}_left_coefficients")[:count]
            right = getattr(self, f"{kind}_right_coefficients")[:count]
            rows, cols, coefficients = self._tangent_entries(pairs, diagonal, left, right)
            delta_rows = delta_rows.index_add(
                0, rows, coefficients.unsqueeze(1) * vh.index_select(0, cols)
            )
        # Paper Eq. (14): map the complete core update to weight space.
        return base + u @ delta_rows

    @torch.no_grad()
    def merge_task_update(self):
        # Algorithm 1 merges the local update before clearing its support and coefficients.
        for kind in ("k", "v"):
            self._weight_slice(kind).copy_(self.adapted_weight(kind))
            setattr(
                self,
                f"{kind}_pair_support",
                torch.empty(0, 2, dtype=torch.long, device=self.qkv.weight.device),
            )
        self.reset_task_parameters()

    def forward(self, x):
        batch, tokens, channels = x.shape
        if self.probe_mode or self.k_u.numel() == 0:
            q, k, v = self.qkv(x).split(self.dim, dim=2)
        else:
            q = F.linear(x, self._weight_slice("q"), self._bias_slice("q"))
            k = F.linear(x, self.adapted_weight("k"), self._bias_slice("k"))
            v = F.linear(x, self.adapted_weight("v"), self._bias_slice("v"))
        q = q.reshape(batch, tokens, self.num_heads, channels // self.num_heads).permute(0, 2, 1, 3)
        k = k.reshape(batch, tokens, self.num_heads, channels // self.num_heads).permute(0, 2, 1, 3)
        v = v.reshape(batch, tokens, self.num_heads, channels // self.num_heads).permute(0, 2, 1, 3)
        attention = (q @ k.transpose(-2, -1)) * self.scale
        attention = self.attn_drop(attention.softmax(dim=-1))
        x = (attention @ v).transpose(1, 2).reshape(batch, tokens, channels)
        return self.proj_drop(self.proj(x))


def _load_local_pretrained(model, path):
    path = Path(path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Pretrained checkpoint not found: {path}")
    if path.suffix.lower() == ".npz":
        if not hasattr(model, "load_pretrained"):
            raise RuntimeError("Installed timm does not support local NPZ loading for this model.")
        model.load_pretrained(str(path))
        return
    checkpoint = torch.load(path, map_location="cpu")
    if isinstance(checkpoint, dict):
        checkpoint = checkpoint.get("state_dict", checkpoint.get("model", checkpoint))
    missing, unexpected = model.load_state_dict(checkpoint, strict=False)
    logging.info("Loaded local checkpoint with %d missing and %d unexpected keys.", len(missing), len(unexpected))


def create_space_backbone(args):
    model_name = args.get("model_name", "vit_base_patch16_224_in21k")
    pretrained_path = str(args.get("pretrained_path", "") or "").strip()
    use_pretrained = bool(args.get("pretrained", True))
    model = timm.create_model(
        model_name,
        pretrained=use_pretrained and not pretrained_path,
        num_classes=0,
    )
    if pretrained_path:
        _load_local_pretrained(model, pretrained_path)

    pair_budget = int(args.get("space_pair_budget", 64))
    for block in model.blocks:
        block.attn = SPACEKVAttention.from_timm_attention(block.attn, pair_budget)
        block.attn.initialize_fixed_basis()
    return model
