import os
import re
from typing import Any
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint
from peft.tuners.lora.layer import Linear
from safetensors.torch import load_file


class HeraLayer(nn.Module):

    def __init__(
        self,
        in_features,
        out_features,
        r,
        dtype,
        use_mixed_cayley=False,
        mixed_cayley_interval=4,
    ):
        super().__init__()
        self.r = r
        self.in_features = in_features
        self.out_features = out_features
        self.use_mixed_cayley = bool(use_mixed_cayley)
        self.mixed_cayley_interval = max(1, int(mixed_cayley_interval))

        assert in_features % r == 0, f"Input dimension {in_features} must be divisible by r={r}"
        assert out_features % r == 0, f"Output dimension {out_features} must be divisible by r={r}"

        self.in_d1 = r
        self.in_d2 = in_features // r
        self.out_d1 = r
        self.out_d2 = out_features // r

        Q_in_1 = self._generate_random_orthogonal(self.in_d1, dtype)
        Q_in_2 = self._generate_random_orthogonal(self.in_d2, dtype)
        self.register_buffer("Q_in_1_frozen", Q_in_1.contiguous())
        self.register_buffer("Q_in_2_frozen", Q_in_2.contiguous())

        self.skew_out_1 = nn.Parameter(torch.empty(self.out_d1, self.out_d1, dtype=dtype))
        self.skew_out_2 = nn.Parameter(torch.empty(self.out_d2, self.out_d2, dtype=dtype))

        self.min_dim = min(in_features, out_features)
        self.raw_sigma = nn.Parameter(torch.zeros(self.min_dim, dtype=dtype))
        self.register_buffer("mixed_cayley_step", torch.zeros((), dtype=torch.long))

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.zeros_(self.skew_out_1)
        nn.init.zeros_(self.skew_out_2)
        nn.init.zeros_(self.raw_sigma)

    def _generate_random_orthogonal(self, dim, dtype) -> torch.Tensor:
        A = torch.randn(dim, dim, dtype=torch.float32)
        Q, R = torch.linalg.qr(A)
        d = torch.diag(R)
        Q = Q * torch.sign(d)
        return Q.to(dtype).contiguous()

    def _get_exact_cayley_matrix(self, skew: torch.Tensor) -> torch.Tensor:
        eye = torch.eye(skew.shape[0], device=skew.device, dtype=torch.float32)
        return torch.linalg.solve((eye + skew).t(), (eye - skew).t()).t()

    def _get_approx_cayley_matrix(self, skew: torch.Tensor) -> torch.Tensor:
        eye = torch.eye(skew.shape[0], device=skew.device, dtype=torch.float32)
        skew_square = skew @ skew
        return eye - 2.0 * skew + 2.0 * skew_square

    def _get_ortho_matrix(self, skew_param: torch.Tensor, use_approx=False) -> torch.Tensor:
        orig_dtype = skew_param.dtype
        param_f32 = skew_param.to(torch.float32)
        skew = 0.5 * (param_f32 - param_f32.t())
        if use_approx:
            Q = self._get_approx_cayley_matrix(skew)
        else:
            Q = self._get_exact_cayley_matrix(skew)
        return Q.to(orig_dtype)

    def _input_rotation_prefix(self, x_view: torch.Tensor) -> torch.Tensor:
        rows_needed = (self.min_dim + self.in_d2 - 1) // self.in_d2
        rotated_cols = torch.matmul(x_view, self.Q_in_2_frozen.t())
        rotated_rows = torch.matmul(self.Q_in_1_frozen[:rows_needed], rotated_cols)
        return rotated_rows.reshape(*x_view.shape[:2], -1)[..., :self.min_dim]

    def _output_rotation_from_prefix(
        self,
        scaled_mid: torch.Tensor,
        Q_out_1: torch.Tensor,
        Q_out_2: torch.Tensor,
    ) -> torch.Tensor:
        B, seq_len, _ = scaled_mid.shape
        rows_needed = (self.min_dim + self.out_d2 - 1) // self.out_d2
        padded_dim = rows_needed * self.out_d2

        if padded_dim == self.min_dim:
            mid_prefix = scaled_mid
        else:
            mid_prefix = scaled_mid.new_zeros(B, seq_len, padded_dim)
            mid_prefix[..., :self.min_dim] = scaled_mid

        mid_view = mid_prefix.view(B, seq_len, rows_needed, self.out_d2)
        rotated_cols = torch.matmul(mid_view, Q_out_2.t())
        delta_view = torch.matmul(Q_out_1[:, :rows_needed], rotated_cols)
        return delta_view.reshape(B, seq_len, self.out_features)

    @torch.no_grad()
    def effective_rank(self, eps: float = 1e-12) -> dict:
        sigma = self.raw_sigma.detach().float().abs()
        sigma_sum = sigma.sum()
        if sigma_sum <= eps:
            return {
                "effective_rank": 0.0,
                "sigma_abs_sum": float(sigma_sum.item()),
                "sigma_abs_max": float(sigma.max().item()) if sigma.numel() > 0 else 0.0,
                "nonzero_count": 0,
                "dim": int(sigma.numel()),
            }

        p = sigma / sigma_sum
        p = p[p > eps]
        entropy = -(p * torch.log(p)).sum()
        return {
            "effective_rank": float(torch.exp(entropy).item()),
            "sigma_abs_sum": float(sigma_sum.item()),
            "sigma_abs_max": float(sigma.max().item()),
            "nonzero_count": int((sigma > eps).sum().item()),
            "dim": int(sigma.numel()),
        }

    def get_output_ortho_matrices(self):
        use_approx = False
        if self.training and self.use_mixed_cayley:
            use_approx = int(self.mixed_cayley_step.item()) % self.mixed_cayley_interval != 0
            self.mixed_cayley_step.add_(1)

        return (
            self._get_ortho_matrix(self.skew_out_1, use_approx=use_approx),
            self._get_ortho_matrix(self.skew_out_2, use_approx=use_approx),
        )

    def forward_with_q(self, x, Q_out_1, Q_out_2, detach_input=False):
        B, seq_len, D_in = x.shape
        dtype = self.skew_out_1.dtype
        x_dtype = x.to(dtype)

        x_view = x_dtype.view(B, seq_len, self.in_d1, self.in_d2)
        if detach_input:
            with torch.no_grad():
                x_rot_prefix = self._input_rotation_prefix(x_view)
        else:
            x_rot_prefix = self._input_rotation_prefix(x_view)
        scaled_mid = x_rot_prefix * self.raw_sigma
        return self._output_rotation_from_prefix(scaled_mid, Q_out_1, Q_out_2)

    def forward(self, x, base_layer):
        del base_layer
        Q_out_1, Q_out_2 = self.get_output_ortho_matrices()
        return self.forward_with_q(x, Q_out_1, Q_out_2)


class HeraLinear(Linear):
    def __init__(self, **kwargs) -> None:
        self.use_hera_checkpoint = kwargs.pop("use_hera_checkpoint", False)
        self.use_hera_detach_input = kwargs.pop("use_hera_detach_input", False)
        self.use_hera_inplace_add = kwargs.pop("use_hera_inplace_add", True)
        self.use_mixed_cayley = kwargs.pop("use_mixed_cayley", False)
        self.mixed_cayley_interval = kwargs.pop("mixed_cayley_interval", 4)
        super().__init__(**kwargs)
        adapter_name = kwargs["adapter_name"]

        weight_dtype = self.lora_A[adapter_name].weight.dtype
        device = self.lora_A[adapter_name].weight.device

        if adapter_name in self.lora_A:
            del self.lora_A[adapter_name]
        if adapter_name in self.lora_B:
            del self.lora_B[adapter_name]

        self.adapter_layer_names = tuple(
            name for name in self.adapter_layer_names if name not in ("lora_A", "lora_B")
        )

        self.hera_layer = nn.ModuleDict({})
        self.hera_init(adapter_name, weight_dtype, device)

    def hera_init(self, adapter_name, dtype, device):
        if "hera_layer" not in self.adapter_layer_names:
            self.adapter_layer_names = self.adapter_layer_names + ("hera_layer",)

        layer = HeraLayer(
            in_features=self.in_features,
            out_features=self.out_features,
            r=self.r[adapter_name],
            dtype=dtype,
            use_mixed_cayley=self.use_mixed_cayley,
            mixed_cayley_interval=self.mixed_cayley_interval,
        ).to(device)

        self.hera_layer[adapter_name] = layer

    def forward(self, x: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        self._check_forward_args(x, *args, **kwargs)
        adapter_names = kwargs.pop("adapter_names", None)
        del adapter_names

        if self.disable_adapters or self.merged:
            return self.base_layer(x, *args, **kwargs)

        result = self.base_layer(x, *args, **kwargs)
        torch_result_dtype = result.dtype

        for active_adapter in self.active_adapters:
            if active_adapter not in self.hera_layer:
                continue

            ortho_sigma_layer = self.hera_layer[active_adapter]
            dropout = self.lora_dropout[active_adapter]
            adapter_input = x.detach() if self.use_hera_detach_input else x
            dropped_x = dropout(adapter_input)
            Q_out_1, Q_out_2 = ortho_sigma_layer.get_output_ortho_matrices()
            if self.training and self.use_hera_checkpoint and torch.is_grad_enabled():
                delta = checkpoint(
                    lambda input_tensor: ortho_sigma_layer.forward_with_q(
                        input_tensor,
                        Q_out_1,
                        Q_out_2,
                        detach_input=self.use_hera_detach_input,
                    ),
                    dropped_x,
                    use_reentrant=False,
                )
            else:
                delta = ortho_sigma_layer.forward_with_q(
                    dropped_x,
                    Q_out_1,
                    Q_out_2,
                    detach_input=self.use_hera_detach_input,
                )

            if self.use_hera_inplace_add:
                result.add_(delta)
            else:
                result = result + delta

        return result.to(torch_result_dtype)

    @torch.no_grad()
    def get_delta_weight(self, adapter_name=None, block_size=1024) -> torch.Tensor:
        adapter_name = adapter_name or self.active_adapters[0]
        if adapter_name not in self.hera_layer:
            raise ValueError(f"HERA adapter '{adapter_name}' not found.")

        ortho_sigma_layer = self.hera_layer[adapter_name]
        device = self.base_layer.weight.device
        compute_dtype = ortho_sigma_layer.raw_sigma.dtype
        weight_dtype = self.base_layer.weight.dtype
        delta_weight = torch.empty(
            self.out_features,
            self.in_features,
            device=device,
            dtype=compute_dtype,
        )
        Q_out_1, Q_out_2 = ortho_sigma_layer.get_output_ortho_matrices()

        for start in range(0, self.in_features, block_size):
            end = min(start + block_size, self.in_features)
            eye_chunk = torch.zeros(
                1,
                end - start,
                self.in_features,
                device=device,
                dtype=compute_dtype,
            )
            columns = torch.arange(start, end, device=device)
            rows = torch.arange(end - start, device=device)
            eye_chunk[0, rows, columns] = 1
            delta_chunk = ortho_sigma_layer.forward_with_q(
                eye_chunk,
                Q_out_1,
                Q_out_2,
                detach_input=True,
            )
            delta_weight[:, start:end] = delta_chunk.squeeze(0).t()

        return delta_weight.to(weight_dtype)

    @torch.no_grad()
    def merge_hera(self, adapter_name=None, block_size=1024):
        delta_weight = self.get_delta_weight(adapter_name=adapter_name, block_size=block_size)
        self.base_layer.weight.data.add_(delta_weight)
        return self.base_layer


def replace_hera_linear(
    model,
    adapter_name="default",
    init_lora_weights=True,
    use_hera_checkpoint=False,
    use_hera_detach_input=False,
    use_hera_inplace_add=True,
    use_mixed_cayley=False,
    mixed_cayley_interval=4,
):
    """Replace active PEFT LoRA linear layers with custom HERA linear layers."""
    for name, module in model.named_modules():
        if isinstance(module, Linear):
            if adapter_name not in module._active_adapter:
                continue

            r = module.r[adapter_name]
            lora_alpha = module.lora_alpha[adapter_name]

            lora_dropout = (
                module.lora_dropout[adapter_name].p
                if isinstance(module.lora_dropout[adapter_name], nn.Dropout)
                else 0
            )

            kwargs = {
                "base_layer": module.base_layer,
                "adapter_name": adapter_name,
                "r": r,
                "lora_alpha": lora_alpha,
                "lora_dropout": lora_dropout,
                "fan_in_fan_out": module.fan_in_fan_out,
                "init_lora_weights": init_lora_weights,
                "use_hera_checkpoint": use_hera_checkpoint,
                "use_hera_detach_input": use_hera_detach_input,
                "use_hera_inplace_add": use_hera_inplace_add,
                "use_mixed_cayley": use_mixed_cayley,
                "mixed_cayley_interval": mixed_cayley_interval,
            }

            hera_linear = HeraLinear(**kwargs)

            parent = model
            submodules = name.split(".")
            for submodule in submodules[:-1]:
                parent = getattr(parent, submodule)
            setattr(parent, submodules[-1], hera_linear)


@torch.no_grad()
def merge_hera_model(model, adapter_name="default", block_size=1024):
    for name, module in list(model.named_modules()):
        if not isinstance(module, HeraLinear):
            continue

        parent = model
        submodules = name.split(".")
        for submodule in submodules[:-1]:
            parent = getattr(parent, submodule)

        merged_layer = module.merge_hera(adapter_name=adapter_name, block_size=block_size)
        setattr(parent, submodules[-1], merged_layer)

    return model


def hera_effective_rank_score(model, eps: float = 1e-12) -> torch.Tensor:
    scores = []

    for module in model.modules():
        if not hasattr(module, "hera_layer"):
            continue

        for ortho_sigma_layer in module.hera_layer.values():
            sigma = ortho_sigma_layer.raw_sigma.float().abs()
            sigma_sum = sigma.sum()
            if sigma_sum <= eps or sigma.numel() <= 1:
                continue

            p = sigma / sigma_sum
            p = p.clamp_min(eps)
            entropy = -(p * torch.log(p)).sum()
            max_entropy = torch.log(torch.tensor(float(sigma.numel()), device=sigma.device, dtype=sigma.dtype))
            scores.append(entropy / max_entropy)

    if scores:
        return torch.stack(scores).mean()

    trainable_param = next((param for param in model.parameters() if param.requires_grad), None)
    if trainable_param is None:
        return torch.tensor(0.0)
    return trainable_param.sum() * 0.0


@torch.no_grad()
def collect_hera_effective_ranks(model, eps: float = 1e-12) -> dict:
    records = {}
    values = []

    for module_name, module in model.named_modules():
        if not hasattr(module, "hera_layer"):
            continue

        for adapter_name, ortho_sigma_layer in module.hera_layer.items():
            stats = ortho_sigma_layer.effective_rank(eps=eps)
            key = f"{module_name}.{adapter_name}" if module_name else adapter_name
            records[key] = stats
            values.append(stats["effective_rank"])

    if values:
        value_tensor = torch.tensor(values, dtype=torch.float32)
        summary = {
            "num_layers": int(value_tensor.numel()),
            "mean_effective_rank": float(value_tensor.mean().item()),
            "min_effective_rank": float(value_tensor.min().item()),
            "max_effective_rank": float(value_tensor.max().item()),
        }
    else:
        summary = {
            "num_layers": 0,
            "mean_effective_rank": 0.0,
            "min_effective_rank": 0.0,
            "max_effective_rank": 0.0,
        }

    return {"summary": summary, "layers": records}


def load_hera_model(model, path, adapter_name="default"):
    """Load adapter weights and map their keys to the HERA adapter namespace."""
    state_dict = load_file(os.path.join(path, "adapter_model.safetensors"))
    new_state_dict = {}
    for key, value in state_dict.items():
        new_key = re.sub(r"lora(.+?)\.", r"lora\1." + adapter_name + ".", key)
        new_state_dict[new_key] = value
    model.load_state_dict(new_state_dict, strict=False)
