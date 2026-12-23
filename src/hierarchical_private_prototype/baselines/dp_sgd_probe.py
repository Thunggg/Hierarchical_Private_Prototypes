"""DP-SGD linear probe and DP-SGD+LA baselines (draft Sec. 5.1, App. B, anchor #23734 App. C.1).

Softmax linear classifier on the frozen features (with bias), trained with
per-example gradient clipping to norm 1, Poisson sampling, and no private early
stopping or private batch-size normalisation (the update is divided by
``q * N_public`` where ``N_public`` is the public benchmark manifest size).
The noise multiplier is calibrated with Google's vetted ``dp_accounting``
subsampled Gaussian RDP accountant (Abadi et al. 2016; Mironov et al. 2019);
an Opacus cross-check is available in ``external_wrappers.OpacusAccountantCheck``.

Supports both the CPU NumPy path (default, zero torch dependency) and an
optional PyTorch GPU/CPU path (``probe_device="auto"|"cuda"``) plus the
logit-adjusted variant ``dp_sgd_la`` (#23734 App. C.1) that composes an
unsubsampled Gaussian class-count release with the DP-SGD steps.
"""
from __future__ import annotations

import math
from functools import cache

import numpy as np
from scipy.special import softmax

from ..data.schemas import Predictions
from ..data.tree import Tree
from ..methods.backoff import candidate_margin
from ..methods.features import bound_features
from ..methods.privacy import noise_constants, rho_for_epsilon, sum_share
from ..utils.seeding import derived_rng
from .base import Mechanism, MechanismContext, MechanismOutput, register

DEFAULT_SAMPLE_RATE = 0.01
DEFAULT_STEPS = 300
DEFAULT_LR = 0.5
DEFAULT_CLIP = 1.0


def dpsgd_epsilon(noise_multiplier: float, sample_rate: float, steps: int, delta: float,
                  extra_rho: float = 0.0) -> float:
    import dp_accounting

    events: list[dp_accounting.DpEvent] = [
        dp_accounting.SelfComposedDpEvent(
            dp_accounting.PoissonSampledDpEvent(sample_rate, dp_accounting.GaussianDpEvent(noise_multiplier)),
            steps,
        )
    ]
    if extra_rho > 0.0:
        # Unsubsampled Gaussian mechanism with privacy parameter rho-zCDP has sigma/Delta = 1/sqrt(2*rho).
        events.append(dp_accounting.GaussianDpEvent(1.0 / math.sqrt(2.0 * extra_rho)))
    composed = events[0] if len(events) == 1 else dp_accounting.ComposedDpEvent(events)
    # Orders >= 1.75: fractional orders closer to 1 do not converge for small sigma and only
    # trigger absl warnings; they never give the minimum in the regimes used here.
    orders = [1 + x / 4.0 for x in range(3, 44)] + list(range(12, 512))
    accountant = dp_accounting.rdp.RdpAccountant(orders)
    accountant.compose(composed)
    return float(accountant.get_epsilon(delta))


@cache
def noise_multiplier(epsilon: float, delta: float, sample_rate: float, steps: int, tol: float = 1e-4,
                     extra_rho: float = 0.0) -> float:
    """Smallest noise multiplier (to ``tol``) whose accountant epsilon is at most ``epsilon``."""
    if extra_rho > 0.0:
        import dp_accounting

        orders = [1 + x / 4.0 for x in range(3, 44)] + list(range(12, 512))
        acc = dp_accounting.rdp.RdpAccountant(orders)
        acc.compose(dp_accounting.GaussianDpEvent(1.0 / math.sqrt(2.0 * extra_rho)))
        if float(acc.get_epsilon(delta)) >= epsilon:
            raise ValueError(f"extra_rho={extra_rho} already exhausts target epsilon={epsilon}")
    lo, hi = 1e-3, 1.0
    while dpsgd_epsilon(hi, sample_rate, steps, delta, extra_rho=extra_rho) > epsilon:
        hi *= 2.0
        if hi > 1e5:
            raise RuntimeError("could not calibrate the DP-SGD noise multiplier")
    while hi - lo > tol * max(1.0, lo):
        mid = 0.5 * (lo + hi)
        if dpsgd_epsilon(mid, sample_rate, steps, delta, extra_rho=extra_rho) > epsilon:
            lo = mid
        else:
            hi = mid
    return hi


def _resolve_device(device: str) -> str:
    if device == "cpu":
        return "cpu"
    try:
        import torch

        if device == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        return device
    except ImportError:
        return "cpu"


def train_probe(x: np.ndarray, y: np.ndarray, n_classes: int, sigma: float, rng: np.random.Generator,
                sample_rate: float = DEFAULT_SAMPLE_RATE, steps: int = DEFAULT_STEPS, lr: float = DEFAULT_LR,
                clip: float = DEFAULT_CLIP, nominal_size: int | None = None, radius: float = 1.0,
                momentum: float = 0.0) -> np.ndarray:
    denominator = max(1.0, sample_rate * (nominal_size if nominal_size else len(y)))
    weight = np.zeros((x.shape[1] + 1, n_classes))
    velocity = np.zeros_like(weight) if momentum > 0.0 else None
    for _ in range(steps):
        chosen = np.flatnonzero(rng.random(len(y)) < sample_rate)  # Poisson sampling
        if len(chosen) == 0:
            gradient = np.zeros_like(weight)
        else:
            features = np.column_stack([bound_features(x[chosen], radius), np.ones(len(chosen))])
            residual = softmax(features @ weight, axis=1)
            residual[np.arange(len(chosen)), y[chosen]] -= 1.0
            norms = np.linalg.norm(features, axis=1) * np.linalg.norm(residual, axis=1)
            scale = 1.0 / np.maximum(1.0, norms / clip)
            gradient = features.T @ (residual * scale[:, None])
        noisy = gradient + rng.normal(0.0, sigma * clip, size=weight.shape)
        step = noisy / denominator
        if velocity is not None:
            velocity = momentum * velocity + step
            weight -= lr * velocity
        else:
            weight -= lr * step
    return weight


def train_probe_torch(x: np.ndarray, y: np.ndarray, n_classes: int, sigma: float, rng: np.random.Generator,
                      sample_rate: float = DEFAULT_SAMPLE_RATE, steps: int = DEFAULT_STEPS, lr: float = DEFAULT_LR,
                      clip: float = DEFAULT_CLIP, nominal_size: int | None = None, radius: float = 1.0,
                      momentum: float = 0.0, device: str = "cuda") -> np.ndarray:
    """PyTorch GPU/CPU equivalent of ``train_probe`` with chunked micro-batches for large class counts."""
    import torch
    import torch.nn.functional as F

    x_tr = torch.tensor(bound_features(x, radius), dtype=torch.float32, device=device)
    y_tr = torch.tensor(y, dtype=torch.long, device=device)
    n, d = x_tr.shape
    denominator = max(1.0, sample_rate * (nominal_size if nominal_size else n))

    w = torch.zeros((n_classes, d), dtype=torch.float32, device=device)
    b = torch.zeros((n_classes,), dtype=torch.float32, device=device)
    v_w = torch.zeros_like(w) if momentum > 0.0 else None
    v_b = torch.zeros_like(b) if momentum > 0.0 else None
    micro_bs = 256 if n_classes > 1000 else 512

    for _ in range(steps):
        chosen_np = np.flatnonzero(rng.random(n) < sample_rate)
        g_w = torch.zeros_like(w)
        g_b = torch.zeros_like(b)
        if len(chosen_np) > 0:
            chosen = torch.tensor(chosen_np, dtype=torch.long, device=device)
            for start in range(0, len(chosen), micro_bs):
                idx = chosen[start:start + micro_bs]
                xb = x_tr[idx]
                yb = y_tr[idx]
                probs = F.softmax(xb @ w.T + b[None, :], dim=1)
                probs[torch.arange(len(yb), device=device), yb] -= 1.0
                norms = torch.sqrt(torch.sum(probs * probs, dim=1) * (torch.sum(xb * xb, dim=1) + 1.0) + 1e-12)
                scale = torch.clamp(clip / norms, max=1.0)
                scaled_err = probs * scale[:, None]
                g_w += scaled_err.T @ xb
                g_b += scaled_err.sum(dim=0)
        noise_w = torch.tensor(rng.normal(0.0, sigma * clip, size=(n_classes, d)), dtype=torch.float32, device=device)
        noise_b = torch.tensor(rng.normal(0.0, sigma * clip, size=(n_classes,)), dtype=torch.float32, device=device)
        step_w = (g_w + noise_w) / denominator
        step_b = (g_b + noise_b) / denominator
        if v_w is not None and v_b is not None:
            v_w = momentum * v_w + step_w
            v_b = momentum * v_b + step_b
            w -= lr * v_w
            b -= lr * v_b
        else:
            w -= lr * step_w
            b -= lr * step_b

    w_np = w.detach().cpu().numpy().T
    b_np = b.detach().cpu().numpy()[None, :]
    return np.vstack([w_np, b_np]).astype(np.float64)


def predict_probe(tree: Tree, weight: np.ndarray, x: np.ndarray, radius: float = 1.0,
                  batch_size: int = 512, logit_offset: np.ndarray | None = None) -> Predictions:
    preds, margins = [], []
    for start in range(0, len(x), batch_size):
        q = bound_features(x[start:start + batch_size], radius)
        logits = q @ weight[:-1] + weight[-1]
        if logit_offset is not None:
            logits = logits + logit_offset[None, :]
        prob = softmax(logits, axis=1)
        best = prob.argmax(axis=1)
        preds.append(tree.leaf_nodes[best])
        margins.append(candidate_margin(prob, best, np.zeros(prob.shape[1])))
    labels, gap = np.concatenate(preds), np.concatenate(margins)
    return Predictions(labels, labels.copy(), gap, gap.copy())


def _run_probe(ctx: MechanismContext, logit_adjust_tau: float = 0.0) -> MechanismOutput:
    opt = ctx.options
    q = float(opt.get("probe_sample_rate", DEFAULT_SAMPLE_RATE))
    steps = int(opt.get("probe_steps", DEFAULT_STEPS))
    lr = float(opt.get("probe_lr", DEFAULT_LR))
    clip = float(opt.get("probe_clip", DEFAULT_CLIP))
    momentum = float(opt.get("probe_momentum", 0.0))
    nominal = opt.get("probe_nominal_size")
    device = _resolve_device(str(opt.get("probe_device", "cpu")))

    extra_rho = 0.0
    logit_offset = None
    if logit_adjust_tau > 0.0:
        total_rho = rho_for_epsilon(ctx.epsilon, ctx.delta)
        gamma = ctx.gamma if ctx.gamma is not None else sum_share(ctx.cache.dim)
        extra_rho = (1.0 - gamma) * total_rho
        _, a_n = noise_constants(ctx.cache.dim, ctx.radius, gamma=gamma)
        var_n = a_n / total_rho
        clean_cnt = np.bincount(np.asarray(ctx.cache.y_train), minlength=ctx.tree.n_leaves).astype(np.float64)
        cnt_rng = derived_rng(ctx.seed, "dp_sgd_la_counts")
        noisy_cnt = clean_cnt + cnt_rng.normal(0.0, math.sqrt(var_n), size=ctx.tree.n_leaves)
        n_hat = np.maximum(noisy_cnt, 1.0)
        priors = n_hat / n_hat.sum()
        logit_offset = -logit_adjust_tau * np.log(np.maximum(priors, 1e-12))

    sigma = noise_multiplier(ctx.epsilon, ctx.delta, q, steps, extra_rho=extra_rho)
    rng = derived_rng(ctx.seed, "dp_sgd_la_probe" if logit_adjust_tau > 0.0 else "dp_sgd_probe")
    nominal_int = int(nominal) if nominal is not None else None
    x_tr = np.asarray(ctx.cache.x_train)
    y_tr = np.asarray(ctx.cache.y_train)
    if device != "cpu":
        weight = train_probe_torch(
            x_tr, y_tr, ctx.tree.n_leaves, sigma, rng,
            sample_rate=q, steps=steps, lr=lr, clip=clip,
            nominal_size=nominal_int, radius=ctx.radius, momentum=momentum, device=device,
        )
    else:
        weight = train_probe(
            x_tr, y_tr, ctx.tree.n_leaves, sigma, rng,
            sample_rate=q, steps=steps, lr=lr, clip=clip,
            nominal_size=nominal_int, radius=ctx.radius, momentum=momentum,
        )
    cal = predict_probe(ctx.tree, weight, ctx.cache.x_cal, ctx.radius, logit_offset=logit_offset)
    test = predict_probe(ctx.tree, weight, ctx.cache.x_test, ctx.radius, logit_offset=logit_offset)
    info = {
        "probe_sigma": sigma,
        "probe_steps": steps,
        "probe_sample_rate": q,
        "probe_device": device,
        "probe_extra_rho": extra_rho,
        "probe_logit_adjust_tau": logit_adjust_tau,
        "probe_epsilon_accountant": dpsgd_epsilon(sigma, q, steps, ctx.delta, extra_rho=extra_rho),
    }
    return MechanismOutput(cal, test, None, info)


@register("dp_sgd")
class DPSGDProbe(Mechanism):
    def run(self, ctx: MechanismContext) -> MechanismOutput:
        return _run_probe(ctx, logit_adjust_tau=0.0)


@register("dp_sgd_la")
class DPSGDLogitAdjustProbe(Mechanism):
    """DP-SGD linear probe with private Logit Adjustment (#23734 Appendix C.1)."""

    def run(self, ctx: MechanismContext) -> MechanismOutput:
        tau = float(ctx.options.get("probe_logit_adjust_tau", 1.0))
        return _run_probe(ctx, logit_adjust_tau=tau)
