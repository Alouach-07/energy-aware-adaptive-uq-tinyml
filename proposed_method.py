"""Confidence-sequence adaptive Monte Carlo dropout for bounded edge inference.

Author: Abdennour Alouach

This module isolates the V4/V6/V9 stopping policy from the experiment notebooks.
Uncertainty is the probability of disagreement between two independent dropout
predicted labels, not a probability of classification error. The confidence
sequence targets that Bernoulli mean conditional on a fixed input and model.

Dependencies: NumPy and SciPy. PyTorch is only needed for infer_torch_model().
Run "python proposed_method.py" for a synthetic demonstration and self-checks.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Callable

import numpy as np
from scipy.special import betaln, xlogy, xlog1py


@dataclass(frozen=True)
class UQResult:
    """Per-input inference output; a zero-pass input has no prediction."""

    probabilities: np.ndarray
    prediction: np.ndarray
    uncertainty: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    radius: np.ndarray
    certified: np.ndarray
    passes: np.ndarray
    disagreements: np.ndarray
    cap: np.ndarray
    tolerance: np.ndarray
    exhausted_uncertified: np.ndarray
    skipped: np.ndarray


def _positive_integer(value: int, name: str) -> int:
    if not isinstance(value, (int, np.integer)) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{name} must be a positive integer.")
    return int(value)


@lru_cache(maxsize=8)
def build_confidence_sequence(
    max_passes: int = 256, alpha: float = 0.05
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Invert the beta-binomial mixture e-process with Beta(1/2,1/2).

    Tables are indexed by the number of disjoint pairs n and disagreements s.
    Lower and upper bisection endpoints are rounded outward, as in V6.
    Entries with s > n are unused. Tables are read-only and cached.
    """
    max_passes = _positive_integer(max_passes, "max_passes")
    if max_passes % 2 or not 0 < alpha < 1:
        raise ValueError("max_passes must be even and 0 < alpha < 1.")
    max_n = max_passes // 2
    lower = np.zeros((max_n + 1, max_n + 1), dtype=np.float64)
    upper = np.ones_like(lower)
    threshold = np.log(1.0 / alpha)

    for n in range(1, max_n + 1):
        s = np.arange(n + 1, dtype=np.float64)
        m = s / n
        log_mix = betaln(s + 0.5, n - s + 0.5) - betaln(0.5, 0.5)

        def rejected(q: np.ndarray) -> np.ndarray:
            return log_mix - xlogy(s, q) - xlog1py(n - s, -q) > threshold

        a, b = np.zeros_like(m), m.copy()
        for _ in range(55):
            mid = (a + b) / 2
            reject = rejected(mid)
            a = np.where(reject, mid, a)
            b = np.where(reject, b, mid)
        lower[n, : n + 1] = a

        a, b = m.copy(), np.ones_like(m)
        for _ in range(55):
            mid = (a + b) / 2
            reject = rejected(mid)
            b = np.where(reject, mid, b)
            a = np.where(reject, a, mid)
        upper[n, : n + 1] = b

    nr, sr = np.indices(lower.shape)
    mean = sr / np.maximum(nr, 1)
    radius = np.maximum(mean - lower, upper - mean)
    for array in (lower, upper, radius):
        array.setflags(write=False)
    return lower, upper, radius


def budget_to_cap(
    available: float | np.ndarray,
    prefix_cost: float,
    suffix_cost: float,
    max_passes: int = 256,
    block: int = 8,
) -> int | np.ndarray:
    """Convert a MAC, energy-model, or other additive cost budget to a cap.

    All costs must use the same units. A zero cap means the budget cannot
    accommodate one complete block after paying the prefix cost. No physical
    energy consumption is inferred by this function.
    """
    max_passes = _positive_integer(max_passes, "max_passes")
    block = _positive_integer(block, "block")
    if block % 2 or max_passes % block:
        raise ValueError("block must be even and divide max_passes.")
    if not np.isfinite(prefix_cost) or not np.isfinite(suffix_cost):
        raise ValueError("Costs must be finite.")
    if prefix_cost < 0 or suffix_cost <= 0:
        raise ValueError("prefix_cost >= 0 and suffix_cost > 0 are required.")
    budget = np.asarray(available, dtype=np.float64)
    if not np.isfinite(budget).all() or (budget < 0).any():
        raise ValueError("Budgets must be finite and nonnegative.")

    with np.errstate(over="ignore"):
        blocks = np.floor((budget - prefix_cost) / suffix_cost / block)
    cap = np.clip(blocks, 0, max_passes // block).astype(np.int64) * block
    # Guard against a floating-point round-up at the budget boundary.
    cap = np.where((cap > 0) & (prefix_cost + cap * suffix_cost > budget),
                   np.maximum(0, cap - block), cap)
    return int(cap) if budget.ndim == 0 else cap


class AdaptiveDisagreementUQ:
    """Sequential inference with per-input budgets and optional risk tolerances.

    The callback draw(ids, k) returns probabilities of shape
    (len(ids), k, n_classes), with fresh independent dropout masks for
    every pass. It is called only for active inputs. Batch normalization must
    remain frozen; no retraining, state updates, or mask reuse is allowed.
    """

    def __init__(
        self, max_passes: int = 256, block: int = 8, alpha: float = 0.05
    ) -> None:
        self.max_passes = _positive_integer(max_passes, "max_passes")
        self.block = _positive_integer(block, "block")
        if self.block % 2 or self.max_passes % self.block:
            raise ValueError("block must be even and divide max_passes.")
        if not 0 < alpha < 1:
            raise ValueError("alpha must be in (0, 1).")
        self.alpha = float(alpha)
        self.lower, self.upper, self.radius = build_confidence_sequence(
            self.max_passes, self.alpha
        )

    def _caps(self, caps: int | np.ndarray | None, n_inputs: int) -> np.ndarray:
        raw = np.asarray(self.max_passes if caps is None else caps)
        if not np.isfinite(raw).all() or not np.equal(raw, np.floor(raw)).all():
            raise ValueError("Caps must be finite integers.")
        if (raw < 0).any() or (raw > self.max_passes).any():
            raise ValueError("Caps must be in [0, max_passes].")
        cap = np.broadcast_to(raw.astype(np.int64), (n_inputs,)).copy()
        if (cap % self.block != 0).any():
            raise ValueError("Every cap must be a multiple of block.")
        return cap

    def infer(
        self,
        draw: Callable[[np.ndarray, int], np.ndarray],
        n_inputs: int,
        n_classes: int,
        caps: int | np.ndarray | None = None,
        epsilon: float | np.ndarray = 0.12,
        *,
        adaptive: bool = True,
        risk_margin_threshold: float | None = None,
    ) -> UQResult:
        """Run real online stopping (or a fixed-cap comparator).

        For input i, stop at the first block for which radius_i <= tolerance_i,
        or at its cap. If risk_margin_threshold is supplied, V4/V6's first-block
        margin rule multiplies epsilon by 0.75 for small margins, 1.25 otherwise.
        The threshold must be fixed using validation data, not the test set.

        Uncertified inputs at the cap are retained. A cap of zero skips inference
        entirely and returns NaNs for probabilities, uncertainty and radius.
        This explicit zero-budget behavior is a standalone API extension.
        """
        n_inputs = _positive_integer(n_inputs, "n_inputs")
        n_classes = _positive_integer(n_classes, "n_classes")
        if n_classes < 2:
            raise ValueError("At least two classes are required.")
        cap = self._caps(caps, n_inputs)
        tolerance = np.broadcast_to(np.asarray(epsilon, dtype=np.float64),
                                    (n_inputs,)).copy()
        if not np.isfinite(tolerance).all() or (tolerance <= 0).any() or (tolerance > 1).any():
            raise ValueError("Each epsilon must be in (0, 1].")
        if risk_margin_threshold is not None and not 0 <= risk_margin_threshold <= 1:
            raise ValueError("risk_margin_threshold must be in [0, 1].")

        probability_sum = np.zeros((n_inputs, n_classes), dtype=np.float64)
        count = np.zeros(n_inputs, dtype=np.int64)
        disagreements = np.zeros(n_inputs, dtype=np.int64)
        active = np.flatnonzero(cap > 0)

        while active.size:
            p = np.asarray(draw(active.copy(), self.block))
            if p.shape != (len(active), self.block, n_classes):
                raise ValueError("draw() returned an unexpected probability shape.")
            if not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
                raise ValueError("draw() must return finite probabilities in [0, 1].")
            if not np.allclose(p.sum(axis=2), 1, atol=2e-5, rtol=0):
                raise ValueError("The probabilities of each pass must sum to one.")

            probability_sum[active] += p.sum(axis=1, dtype=np.float64)
            labels = p.argmax(axis=-1)
            disagreements[active] += (labels[:, 0::2] != labels[:, 1::2]).sum(axis=1)
            count[active] += self.block
            pairs = count[active] // 2

            if risk_margin_threshold is not None:
                first = active[count[active] == self.block]
                if first.size:
                    top = np.sort(probability_sum[first] / self.block, axis=1)
                    margin = top[:, -1] - top[:, -2]
                    tolerance[first] *= np.where(margin < risk_margin_threshold, .75, 1.25)

            radius = self.radius[pairs, disagreements[active]]
            stop = count[active] >= cap[active]
            if adaptive:
                stop |= radius <= tolerance[active]
            active = active[~stop]

        valid = count > 0
        pairs = count[valid] // 2
        s = disagreements[valid]
        probabilities = np.full((n_inputs, n_classes), np.nan)
        probabilities[valid] = probability_sum[valid] / count[valid, None]
        prediction = np.full(n_inputs, -1, dtype=np.int64)
        prediction[valid] = probabilities[valid].argmax(axis=1)
        uncertainty = np.full(n_inputs, np.nan)
        uncertainty[valid] = s / pairs
        lo, hi = np.zeros(n_inputs), np.ones(n_inputs)
        radius = np.full(n_inputs, np.nan)
        lo[valid], hi[valid] = self.lower[pairs, s], self.upper[pairs, s]
        radius[valid] = self.radius[pairs, s]
        certified = valid & (radius <= tolerance)
        return UQResult(
            probabilities=probabilities, prediction=prediction,
            uncertainty=uncertainty, lower=lo, upper=hi, radius=radius,
            certified=certified, passes=count, disagreements=disagreements,
            cap=cap, tolerance=tolerance,
            exhausted_uncertified=valid & (count == cap) & ~certified,
            skipped=~valid,
        )

    def from_trace(
        self,
        probabilities: np.ndarray,
        caps: int | np.ndarray | None = None,
        epsilon: float | np.ndarray = 0.12,
        *,
        adaptive: bool = True,
        risk_margin_threshold: float | None = None,
    ) -> UQResult:
        """Replay a precomputed MC trace, as in the paired evaluations in V9.

        This evaluates the stopping policy; it does not save work already
        spent generating the trace. Use infer() for genuine early stopping.
        """
        p = np.asarray(probabilities)
        if p.ndim != 3:
            raise ValueError("probabilities must have shape (N, T, C).")
        cap = self._caps(caps, len(p))
        if cap.max(initial=0) > p.shape[1]:
            raise ValueError("The supplied trace is shorter than a requested cap.")
        offset = 0

        def draw(ids: np.ndarray, k: int) -> np.ndarray:
            nonlocal offset
            block = p[ids, offset:offset + k, :]
            offset += k
            return block

        return self.infer(draw, len(p), p.shape[2], cap, epsilon,
                          adaptive=adaptive,
                          risk_margin_threshold=risk_margin_threshold)


def infer_torch_model(
    model,
    inputs,
    n_classes: int,
    *,
    policy: AdaptiveDisagreementUQ | None = None,
    caps: int | np.ndarray | None = None,
    epsilon: float | np.ndarray = 0.12,
    adaptive: bool = True,
    risk_margin_threshold: float | None = None,
) -> UQResult:
    """Adapter for the V4/V6 TinyNet API, with prefix() and tail(z, stochastic=True).

    Inputs must already be normalized exactly as during training. Provide a
    small batch (e.g., 16–32 inputs); prefix features are cached only for
    nonzero-budget inputs. The model remains in evaluation mode throughout.
    The floating-point implementation is not the INT8 Arduino voting kernel.
    """
    import torch

    policy = policy if policy is not None else AdaptiveDisagreementUQ()
    cap = policy._caps(caps, len(inputs))
    allowed = np.flatnonzero(cap > 0)
    slot = np.full(len(inputs), -1, dtype=np.int64)
    slot[allowed] = np.arange(len(allowed))
    model.eval()
    with torch.inference_mode():
        device = next(model.parameters()).device
        if len(allowed):
            allowed_t = torch.as_tensor(allowed, device=inputs.device)
            features = model.prefix(inputs.index_select(0, allowed_t).to(device))
        else:
            features = None

        def draw(ids: np.ndarray, k: int) -> np.ndarray:
            indices = torch.as_tensor(slot[ids], device=device)
            z = features.index_select(0, indices)
            # Repeated feature vectors receive fresh masks in the stochastic tail.
            repeated = z.repeat((k,) + (1,) * (z.ndim - 1))
            return (model.tail(repeated, stochastic=True).softmax(-1)
                    .reshape(k, len(ids), n_classes).transpose(0, 1)
                    .contiguous().cpu().numpy())

        return policy.infer(draw, len(inputs), n_classes, cap, epsilon,
                            adaptive=adaptive,
                            risk_margin_threshold=risk_margin_threshold)


def _self_test() -> None:
    policy = AdaptiveDisagreementUQ()
    # A stable class, a mixed sequence, and an input with no admissible budget.
    trace = np.zeros((3, 256, 2), dtype=np.float64)
    trace[:, :, 0] = 1.0
    trace[1, 1::4, :] = (0.0, 1.0)
    cap = np.array([256, 256, 0])
    result = policy.from_trace(trace, caps=cap)
    assert result.passes[0] < result.passes[1]
    assert result.certified[0]
    assert result.skipped[2] and result.prediction[2] == -1
    assert np.isnan(result.uncertainty[2])
    assert np.all(result.passes <= cap)
    assert np.all(result.radius[result.certified] <= result.tolerance[result.certified])
    assert np.allclose(result.probabilities[~result.skipped].sum(axis=1), 1)
    fixed = policy.from_trace(trace, caps=cap, adaptive=False)
    assert np.array_equal(fixed.passes, cap)
    assert budget_to_cap(100, 20, 2) == 40
    assert budget_to_cap(25, 20, 2) == 0

    # Optional numerical coverage diagnostic; not a proof of the bound.
    rng = np.random.default_rng(82)
    coverages = []
    for q in (0., .01, .05, .2, .5, .8, 1.):
        ss = rng.binomial(1, q, size=(5000, 128)).cumsum(axis=1)
        covered = np.ones(len(ss), dtype=bool)
        for t in range(8, 257, 8):
            n = t // 2
            s = ss[:, n - 1]
            covered &= (policy.lower[n, s] <= q) & (q <= policy.upper[n, s])
        coverages.append(covered.mean())
    assert min(coverages) >= 0.95 - 0.015
    print("Synthetic demonstration (not experiment results):")
    for i in range(3):
        print(f"Input {i}: passes={result.passes[i]}, "
              f"uncertainty={result.uncertainty[i]:.4f}, "
              f"certified={bool(result.certified[i])}")
    print(f"Minimum simulated simultaneous coverage: {min(coverages):.4f}")
    print("All self-checks passed.")


if __name__ == "__main__":
    _self_test()
