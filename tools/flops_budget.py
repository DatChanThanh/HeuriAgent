"""Estimated preprocessing FLOPs gate for SigAgent.

Counts dispatched ATen operations for a concrete forward pass. Unknown ops
are rejected, not counted as zero. This is an analytical cost model, not a
hardware measurement, static proof, or security sandbox. Use reviewed code
only. The allowed operations can be extended with documented cost rules.
Tested with the HeuristicEnhancer class in SigAgent/TEST.py.
"""
import math
from collections import Counter
import torch
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode

MAX_FLOPS = 100_000_000

class BudgetViolation(RuntimeError):
    pass

# Zero floating-point arithmetic (not zero latency or memory cost).
_METADATA = set('view _unsafe_view reshape transpose t permute expand unsqueeze squeeze detach alias clone contiguous _to_copy slice select narrow split split_with_sizes unbind cat stack repeat as_strided lift_fresh lift_fresh_copy empty empty_like zeros zeros_like ones ones_like full full_like eye diag_embed'.split())
_POINTWISE = set('add sub rsub mul div true_divide neg abs square pow sqrt rsqrt reciprocal tanh sigmoid relu clamp clamp_min clamp_max exp log log2 sin cos maximum minimum where eq ne gt ge lt le'.split())
_REDUCE = set('mean sum amax amin'.split())
_SUPPORTED = _METADATA | _POINTWISE | _REDUCE | {'bmm', 'mm', '_fft_r2c', '_fft_c2r', '_fft_c2c', '_linalg_eigh', 'hann_window', 'linspace'}

class FlopCounter(TorchDispatchMode):
    def __init__(self, limit=MAX_FLOPS):
        self.limit = limit
        self.total = 0
        self.by_op = Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        name = func._schema.name.split('::')[-1]
        if name not in _SUPPORTED:
            raise BudgetViolation(f'Unsupported FLOPs operator: {func}')
        # This code is not a resource sandbox; an approved op can still OOM.
        out = func(*args, **kwargs)
        cost = 0
        if name in _POINTWISE:
            if not isinstance(out, torch.Tensor):
                raise BudgetViolation(f'Unexpected output for {func}')
            # Convention: 1 estimated operation per real scalar elementary
            # op; 6 for complex multiplication (conservative for real mask).
            cost = out.numel()
            if out.is_complex():
                if name not in {'mul','add','sub','neg'}:
                    raise BudgetViolation(f'No complex cost rule: {func}')
                cost *= 6 if name == 'mul' else 2
        elif name in _REDUCE:
            if args[0].is_complex():
                raise BudgetViolation(f'No complex reduction cost: {func}')
            cost = args[0].numel()
        elif name in {'mm','bmm'}:
            if args[0].is_complex() or args[1].is_complex():
                raise BudgetViolation(f'No complex matrix product cost: {func}')
            cost = 2 * out.numel() * args[0].shape[-1]
        elif name.startswith('_fft_'):
            # Same FFT approximation as TEST.py: 5*N*log2(N) per transform.
            real_grid = out if name == '_fft_c2r' else args[0]
            axes = args[1]
            n = math.prod(real_grid.shape[d] for d in axes)
            cost = 5 * real_grid.numel() * math.log2(max(n,1))
        elif name == '_linalg_eigh':
            a = args[0]
            if a.is_complex() or a.shape[-2:] != (3,3):
                raise BudgetViolation('Only real 3x3 eigendecomposition is supported')
            cost = 200 * (a.numel() // 9)
        elif name == 'hann_window':
            cost = 5 * out.numel()
        elif name == 'linspace':
            cost = 2 * out.numel()
        self.total += cost
        self.by_op[name] += cost
        if self.total > self.limit:
            raise BudgetViolation(f'FLOPs budget exceeded: {self.total/1e6:.4f} > {self.limit/1e6:.4f} MFLOPs')
        return out

@torch.no_grad()
def check_heuristic(heuristic, device=None, max_flops=MAX_FLOPS):
    """Check one deterministic, single-spectrogram forward pass (float32)."""
    if sum(p.numel() for p in heuristic.parameters()) != 0:
        raise BudgetViolation('Heuristic must not contain nn.Parameter tensors')
    if device is None:
        device = next(heuristic.buffers(), torch.empty(0)).device
    heuristic = heuristic.to(device).eval()
    # Fixed probe independent of global random state.
    x = torch.randn((1,3,224,224), generator=torch.Generator().manual_seed(0)).to(device)
    counter = FlopCounter(max_flops)
    with counter:
        y = heuristic(x)
    if not isinstance(y, torch.Tensor) or y.shape != x.shape:
        raise BudgetViolation('Heuristic changed input shape')
    if not torch.isfinite(y).all().item():
        raise BudgetViolation('Heuristic produced non-finite values')
    return {'flops': counter.total, 'mflops': counter.total/1e6, 'by_op': dict(counter.by_op)}

class BudgetedHeuristic(nn.Module):
    """Optional runtime gate: also count each actual validation forward.

    The batch budget is B times the single-input budget. This verifies the
    average per-sample cost of each executed batch; shared batch overhead can
    make this differ from B=1. It does not prove a bound for untested inputs.
    """
    def __init__(self, heuristic, max_flops=MAX_FLOPS):
        super().__init__()
        self.heuristic = heuristic
        self.max_flops = max_flops
        self.last_mflops_per_sample = None

    def forward(self,x):
        if x.ndim != 4 or tuple(x.shape[1:]) != (3,224,224):
            raise BudgetViolation('Unexpected input shape')
        with FlopCounter(self.max_flops * x.shape[0]) as counter:
            y = self.heuristic(x)
        if not isinstance(y, torch.Tensor) or y.shape != x.shape:
            raise BudgetViolation('Heuristic changed input shape')
        if not torch.isfinite(y).all().item():
            raise BudgetViolation('Heuristic produced non-finite values')
        self.last_mflops_per_sample = counter.total / x.shape[0] / 1e6
        return y
