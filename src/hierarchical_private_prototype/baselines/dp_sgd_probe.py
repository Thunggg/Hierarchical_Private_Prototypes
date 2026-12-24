"""DP-SGD / DP-AdamW linear probe and DP-SGD+LA baselines (draft Sec. 5.1, App. B, anchor #23734 App. C.1).

Softmax linear classifier on frozen features (with bias), trained with
per-sample L2 feature normalization, exact analytical per-example gradient
clipping to norm ``clip``, Poisson subsampling, DP-AdamW (default) or SGD+momentum
with cosine LR decay, decoupled weight decay outside clipping, and no private
early stopping or private batch-size normalization (the update is divided by
``q * N_public``). Moments in DP-AdamW are updated strictly from the DP-noised
clipped average gradients, so AdamW state is pure post-processing with zero extra
privacy cost.

The noise multiplier is calibrated with Google's vetted ``dp_accounting``
subsampled Gaussian RDP accountant (Abadi et al. 2016; Mironov et al. 2019);
an Opacus cross-check is available in ``external_wrappers.OpacusAccountantCheck``.

Supports both a NumPy CPU path and a micro-batched PyTorch CUDA/CPU path
(``probe_device="auto"|"cuda"|"cpu"``), plus the logit-adjusted variant
``dp_sgd_la`` (Menon et al. 2021; #23734 App. C.1) that composes an unsubsampled
Gaussian class-count release with the DP-SGD/DP-AdamW steps using noise-aware
prior smoothing.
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
from ..methods.privacy import rho_for_epsilon
from ..utils.seeding import derived_rng
from .base import Mechanism, MechanismContext, MechanismOutput, register

DEFAULT_OPTIMIZER = "adamw"
DEFAULT_SAMPLE_RATE = 0.05
DEFAULT_STEPS = 800
DEFAULT_LR = 0.05
DEFAULT_CLIP = 1.0
DEFAULT_MOMENTUM = 0.9
DEFAULT_BETA1 = 0.9
DEFAULT_BETA2 = 0.999
DEFAULT_ADAM_EPS = 1e-8
DEFAULT_WEIGHT_DECAY = 1e-4
DEFAULT_LR_SCHEDULE = "cosine"
DEFAULT_PRIOR_RHO_SHARE = 0.05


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


def _step_lr(base_lr: float, step: int, total_steps: int, schedule: str) -> float:
    if schedule == "constant" or total_steps <= 1:
        return base_lr
    if schedule == "cosine":
        lr_min = 0.01 * base_lr
        return lr_min + 0.5 * (base_lr - lr_min) * (1.0 + math.cos(math.pi * step / total_steps))
    raise ValueError(f"unknown lr_schedule {schedule!r}")


def analytical_clipped_grad_numpy(
    xb: np.ndarray,
    yb: np.ndarray,
    w: np.ndarray,
    b: np.ndarray,
    clip: float,
    logit_prior_shift: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact analytical per-sample gradient clipping for linear softmax classifier.

    For logits ``z = X W^T + b (+ logit_prior_shift)`` and residual
    ``e = softmax(z) - one_hot(y)``, the exact per-sample L2 gradient norm wrt
    ``(W, b)`` is ``||e_i||_2 * sqrt(||x_i||_2^2 + 1)``.
    """
    logits = xb @ w.T + b[None, :]
    if logit_prior_shift is not None:
        logits = logits + logit_prior_shift[None, :]
    err = softmax(logits, axis=1)
    err[np.arange(len(yb)), yb] -= 1.0
    x_norm2 = np.sum(xb * xb, axis=1)
    e_norm = np.linalg.norm(err, axis=1)
    norms = e_norm * np.sqrt(x_norm2 + 1.0)
    scale = np.minimum(1.0, clip / (norms + 1e-12))
    scaled_err = err * scale[:, None]
    return scaled_err.T @ xb, scaled_err.sum(axis=0)


def analytical_clipped_grad_torch(
    xb: "torch.Tensor",  # type: ignore[name-defined]
    yb: "torch.Tensor",  # type: ignore[name-defined]
    w: "torch.Tensor",  # type: ignore[name-defined]
    b: "torch.Tensor",  # type: ignore[name-defined]
    clip: float,
    logit_prior_shift: "torch.Tensor | None" = None,  # type: ignore[name-defined]
) -> tuple["torch.Tensor", "torch.Tensor"]:  # type: ignore[name-defined]
    """PyTorch version of exact analytical per-sample gradient clipping."""
    import torch
    import torch.nn.functional as F

    logits = xb @ w.T + b[None, :]
    if logit_prior_shift is not None:
        logits = logits + logit_prior_shift[None, :]
    err = F.softmax(logits, dim=1)
    err[torch.arange(len(yb), device=xb.device), yb] -= 1.0
    x_norm2 = torch.sum(xb * xb, dim=1)
    e_norm = torch.linalg.vector_norm(err, dim=1)
    norms = e_norm * torch.sqrt(x_norm2 + 1.0)
    scale = torch.clamp(clip / (norms + 1e-12), max=1.0)
    scaled_err = err * scale[:, None]
    return scaled_err.T @ xb, scaled_err.sum(dim=0)


def train_probe(
    x: np.ndarray,
    y: np.ndarray,
    n_classes: int,
    sigma: float,
    rng: np.random.Generator,
    sample_rate: float = DEFAULT_SAMPLE_RATE,
    steps: int = DEFAULT_STEPS,
    lr: float = DEFAULT_LR,
    clip: float = DEFAULT_CLIP,
    nominal_size: int | None = None,
    radius: float = 1.0,
    momentum: float = DEFAULT_MOMENTUM,
    weight_decay: float = DEFAULT_WEIGHT_DECAY,
    lr_schedule: str = DEFAULT_LR_SCHEDULE,
    logit_prior_shift: np.ndarray | None = None,
    optimizer: str = DEFAULT_OPTIMIZER,
    beta1: float = DEFAULT_BETA1,
    beta2: float = DEFAULT_BETA2,
    adam_eps: float = DEFAULT_ADAM_EPS,
) -> np.ndarray:
    if optimizer not in ("adamw", "sgd"):
        raise ValueError(f"optimizer must be 'adamw' or 'sgd', got {optimizer!r}")
    x_norm = bound_features(x, radius)
    n, d = x_norm.shape
    denominator = max(1.0, sample_rate * (nominal_size if nominal_size else n))
    w = np.zeros((n_classes, d), dtype=np.float64)
    b = np.zeros((n_classes,), dtype=np.float64)
    if optimizer == "adamw":
        m_w = np.zeros_like(w)
        m_b = np.zeros_like(b)
        v_w = np.zeros_like(w)
        v_b = np.zeros_like(b)
    else:
        m_w = np.zeros_like(w) if momentum > 0.0 else None
        m_b = np.zeros_like(b) if momentum > 0.0 else None
        v_w = v_b = None
    micro_bs = 256 if n_classes > 1000 else 512

    for step_idx in range(steps):
        chosen = np.flatnonzero(rng.random(n) < sample_rate)  # Poisson sampling
        g_w = np.zeros_like(w)
        g_b = np.zeros_like(b)
        for start in range(0, len(chosen), micro_bs):
            idx = chosen[start:start + micro_bs]
            dg_w, dg_b = analytical_clipped_grad_numpy(
                x_norm[idx], y[idx], w, b, clip, logit_prior_shift=logit_prior_shift
            )
            g_w += dg_w
            g_b += dg_b
        noisy_w = g_w + rng.normal(0.0, sigma * clip, size=w.shape)
        noisy_b = g_b + rng.normal(0.0, sigma * clip, size=b.shape)
        avg_w = noisy_w / denominator
        avg_b = noisy_b / denominator
        lr_t = _step_lr(lr, step_idx, steps, lr_schedule)
        if weight_decay > 0.0:
            w *= 1.0 - lr_t * weight_decay
        if optimizer == "adamw":
            t = step_idx + 1
            m_w = beta1 * m_w + (1.0 - beta1) * avg_w
            m_b = beta1 * m_b + (1.0 - beta1) * avg_b
            v_w = beta2 * v_w + (1.0 - beta2) * (avg_w * avg_w)
            v_b = beta2 * v_b + (1.0 - beta2) * (avg_b * avg_b)
            m_w_hat = m_w / (1.0 - beta1**t)
            m_b_hat = m_b / (1.0 - beta1**t)
            v_w_hat = v_w / (1.0 - beta2**t)
            v_b_hat = v_b / (1.0 - beta2**t)
            w -= lr_t * m_w_hat / (np.sqrt(v_w_hat) + adam_eps)
            b -= lr_t * m_b_hat / (np.sqrt(v_b_hat) + adam_eps)
        elif m_w is not None and m_b is not None:
            m_w = momentum * m_w + avg_w
            m_b = momentum * m_b + avg_b
            w -= lr_t * m_w
            b -= lr_t * m_b
        else:
            w -= lr_t * avg_w
            b -= lr_t * avg_b
    return np.vstack([w.T, b[None, :]]).astype(np.float64)


def train_probe_torch(
    x: np.ndarray,
    y: np.ndarray,
    n_classes: int,
    sigma: float,
    rng: np.random.Generator,
    sample_rate: float = DEFAULT_SAMPLE_RATE,
    steps: int = DEFAULT_STEPS,
    lr: float = DEFAULT_LR,
    clip: float = DEFAULT_CLIP,
    nominal_size: int | None = None,
    radius: float = 1.0,
    momentum: float = DEFAULT_MOMENTUM,
    weight_decay: float = DEFAULT_WEIGHT_DECAY,
    lr_schedule: str = DEFAULT_LR_SCHEDULE,
    logit_prior_shift: np.ndarray | None = None,
    device: str = "cuda",
    optimizer: str = DEFAULT_OPTIMIZER,
    beta1: float = DEFAULT_BETA1,
    beta2: float = DEFAULT_BETA2,
    adam_eps: float = DEFAULT_ADAM_EPS,
) -> np.ndarray:
    """PyTorch GPU/CPU equivalent of ``train_probe`` with chunked micro-batches for large class counts."""
    import torch

    if optimizer not in ("adamw", "sgd"):
        raise ValueError(f"optimizer must be 'adamw' or 'sgd', got {optimizer!r}")
    x_tr = torch.tensor(bound_features(x, radius), dtype=torch.float32, device=device)
    y_tr = torch.tensor(y, dtype=torch.long, device=device)
    shift_tr = (
        torch.tensor(logit_prior_shift, dtype=torch.float32, device=device)
        if logit_prior_shift is not None
        else None
    )
    n, d = x_tr.shape
    denominator = max(1.0, sample_rate * (nominal_size if nominal_size else n))

    w = torch.zeros((n_classes, d), dtype=torch.float32, device=device)
    b = torch.zeros((n_classes,), dtype=torch.float32, device=device)
    if optimizer == "adamw":
        m_w = torch.zeros_like(w)
        m_b = torch.zeros_like(b)
        v_w = torch.zeros_like(w)
        v_b = torch.zeros_like(b)
    else:
        m_w = torch.zeros_like(w) if momentum > 0.0 else None
        m_b = torch.zeros_like(b) if momentum > 0.0 else None
        v_w = v_b = None
    micro_bs = 128 if n_classes > 4000 else (256 if n_classes > 1000 else 512)

    for step_idx in range(steps):
        chosen_np = np.flatnonzero(rng.random(n) < sample_rate)
        g_w = torch.zeros_like(w)
        g_b = torch.zeros_like(b)
        if len(chosen_np) > 0:
            chosen = torch.tensor(chosen_np, dtype=torch.long, device=device)
            for start in range(0, len(chosen), micro_bs):
                idx = chosen[start:start + micro_bs]
                dg_w, dg_b = analytical_clipped_grad_torch(
                    x_tr[idx], y_tr[idx], w, b, clip, logit_prior_shift=shift_tr
                )
                g_w += dg_w
                g_b += dg_b
        noise_w = torch.tensor(rng.normal(0.0, sigma * clip, size=(n_classes, d)), dtype=torch.float32, device=device)
        noise_b = torch.tensor(rng.normal(0.0, sigma * clip, size=(n_classes,)), dtype=torch.float32, device=device)
        avg_w = (g_w + noise_w) / denominator
        avg_b = (g_b + noise_b) / denominator
        lr_t = _step_lr(lr, step_idx, steps, lr_schedule)
        if weight_decay > 0.0:
            w *= 1.0 - lr_t * weight_decay
        if optimizer == "adamw":
            t = step_idx + 1
            m_w = beta1 * m_w + (1.0 - beta1) * avg_w
            m_b = beta1 * m_b + (1.0 - beta1) * avg_b
            v_w = beta2 * v_w + (1.0 - beta2) * (avg_w * avg_w)
            v_b = beta2 * v_b + (1.0 - beta2) * (avg_b * avg_b)
            m_w_hat = m_w / (1.0 - beta1**t)
            m_b_hat = m_b / (1.0 - beta1**t)
            v_w_hat = v_w / (1.0 - beta2**t)
            v_b_hat = v_b / (1.0 - beta2**t)
            w -= lr_t * m_w_hat / (torch.sqrt(v_w_hat) + adam_eps)
            b -= lr_t * m_b_hat / (torch.sqrt(v_b_hat) + adam_eps)
        elif m_w is not None and m_b is not None:
            m_w = momentum * m_w + avg_w
            m_b = momentum * m_b + avg_b
            w -= lr_t * m_w
            b -= lr_t * m_b
        else:
            w -= lr_t * avg_w
            b -= lr_t * avg_b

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


def dp_class_priors(
    y_train: np.ndarray,
    n_classes: int,
    extra_rho: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Release DP class counts under Gaussian zCDP ``extra_rho`` with noise-aware smoothing.

    Sensitivity of the histogram is 1, so Gaussian variance ``1 / (2 * extra_rho)``
    achieves ``extra_rho``-zCDP. Post-processes noisy counts via
    ``n_hat = max(noisy_cnt, 0) + max(1.0, std)`` so ``log(priors)`` never
    blows up on rare classes at low epsilon.
    """
    if extra_rho <= 0.0:
        raise ValueError("extra_rho must be positive for DP class prior release")
    std_cnt = 1.0 / math.sqrt(2.0 * extra_rho)
    clean_cnt = np.bincount(np.asarray(y_train), minlength=n_classes).astype(np.float64)
    noisy_cnt = clean_cnt + rng.normal(0.0, std_cnt, size=n_classes)
    smoothing = max(1.0, std_cnt)
    n_hat = np.maximum(noisy_cnt, 0.0) + smoothing
    priors = n_hat / n_hat.sum()
    log_priors = np.log(np.maximum(priors, 1e-12))
    log_priors = log_priors - float(np.mean(log_priors))
    return priors, log_priors


def _run_probe(ctx: MechanismContext, logit_adjust_tau: float = 0.0) -> MechanismOutput:
    opt = ctx.options
    optimizer = str(opt.get("probe_optimizer", DEFAULT_OPTIMIZER)).lower()
    q = float(opt.get("probe_sample_rate", DEFAULT_SAMPLE_RATE))
    steps = int(opt.get("probe_steps", DEFAULT_STEPS))
    lr = float(opt.get("probe_lr", DEFAULT_LR))
    clip = float(opt.get("probe_clip", DEFAULT_CLIP))
    momentum = float(opt.get("probe_momentum", DEFAULT_MOMENTUM))
    beta1 = float(opt.get("probe_beta1", DEFAULT_BETA1))
    beta2 = float(opt.get("probe_beta2", DEFAULT_BETA2))
    adam_eps = float(opt.get("probe_adam_eps", DEFAULT_ADAM_EPS))
    weight_decay = float(opt.get("probe_weight_decay", DEFAULT_WEIGHT_DECAY))
    lr_schedule = str(opt.get("probe_lr_schedule", DEFAULT_LR_SCHEDULE))
    la_mode = str(opt.get("probe_la_mode", "posthoc"))
    nominal = opt.get("probe_nominal_size")
    device = _resolve_device(str(opt.get("probe_device", "auto")))

    extra_rho = 0.0
    train_prior_shift = None
    eval_logit_offset = None
    if logit_adjust_tau > 0.0:
        if la_mode not in ("posthoc", "train"):
            raise ValueError(f"probe_la_mode must be 'posthoc' or 'train', got {la_mode!r}")
        total_rho = rho_for_epsilon(ctx.epsilon, ctx.delta)
        prior_share = float(opt.get("probe_prior_rho_share", DEFAULT_PRIOR_RHO_SHARE))
        if not 0.0 < prior_share < 1.0:
            raise ValueError("probe_prior_rho_share must lie in (0, 1)")
        extra_rho = prior_share * total_rho
        cnt_rng = derived_rng(ctx.seed, "dp_sgd_la_counts")
        _, log_priors = dp_class_priors(np.asarray(ctx.cache.y_train), ctx.tree.n_leaves, extra_rho, cnt_rng)
        if la_mode == "train":
            # Menon et al. (2021) training-time LA: CE(z + tau * log(pi), y), predict argmax(z)
            train_prior_shift = logit_adjust_tau * log_priors
        else:
            # Menon et al. (2021) post-hoc LA: train standard CE(z, y), predict argmax(z - tau * log(pi))
            eval_logit_offset = -logit_adjust_tau * log_priors

    sigma = noise_multiplier(ctx.epsilon, ctx.delta, q, steps, extra_rho=extra_rho)
    rng = derived_rng(ctx.seed, "dp_sgd_la_probe" if logit_adjust_tau > 0.0 else "dp_sgd_probe")
    nominal_int = int(nominal) if nominal is not None else None
    x_tr = np.asarray(ctx.cache.x_train)
    y_tr = np.asarray(ctx.cache.y_train)
    if device != "cpu":
        weight = train_probe_torch(
            x_tr, y_tr, ctx.tree.n_leaves, sigma, rng,
            sample_rate=q, steps=steps, lr=lr, clip=clip,
            nominal_size=nominal_int, radius=ctx.radius, momentum=momentum,
            weight_decay=weight_decay, lr_schedule=lr_schedule,
            logit_prior_shift=train_prior_shift, device=device,
            optimizer=optimizer, beta1=beta1, beta2=beta2, adam_eps=adam_eps,
        )
    else:
        weight = train_probe(
            x_tr, y_tr, ctx.tree.n_leaves, sigma, rng,
            sample_rate=q, steps=steps, lr=lr, clip=clip,
            nominal_size=nominal_int, radius=ctx.radius, momentum=momentum,
            weight_decay=weight_decay, lr_schedule=lr_schedule,
            logit_prior_shift=train_prior_shift,
            optimizer=optimizer, beta1=beta1, beta2=beta2, adam_eps=adam_eps,
        )
    cal = predict_probe(ctx.tree, weight, ctx.cache.x_cal, ctx.radius, logit_offset=eval_logit_offset)
    test = predict_probe(ctx.tree, weight, ctx.cache.x_test, ctx.radius, logit_offset=eval_logit_offset)
    info = {
        "probe_optimizer": optimizer,
        "probe_sigma": sigma,
        "probe_steps": steps,
        "probe_sample_rate": q,
        "probe_lr": lr,
        "probe_momentum": momentum,
        "probe_beta1": beta1,
        "probe_beta2": beta2,
        "probe_adam_eps": adam_eps,
        "probe_weight_decay": weight_decay,
        "probe_lr_schedule": lr_schedule,
        "probe_device": device,
        "probe_extra_rho": extra_rho,
        "probe_logit_adjust_tau": logit_adjust_tau,
        "probe_la_mode": la_mode if logit_adjust_tau > 0.0 else "none",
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
