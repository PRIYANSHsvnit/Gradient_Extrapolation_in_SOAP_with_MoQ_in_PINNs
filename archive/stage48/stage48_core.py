"""Stage 48 core = Stage 47 core + run-level beta1 for the extrapolating arms (new settings of the stability law):
  adam_moq_b1x       : torch Adam fed the MoQ gradient, betas (beta1, 0.999)
  vyas_soap_moq_b1x  : Vyas SOAP fed the MoQ gradient, betas (beta1, 0.95)
  All other arms are unchanged (bit-identical to Stage 47).
--- Stage 47 docstring ---
Stage 47 core = Stage 46 core + review-gap options (all defaults reproduce Stage 46 bit-for-bit):
  pde "kovasznay01"   : Kovasznay flow (Re 40) on the source study's domain [0,1]^2
  run-level "wc"      : constraint weight in the loss (default 20.0)
  run-level "arch"    : "mlp" (default) | "ff" = fixed Fourier features [cos 2piBx, sin 2piBx], B ~ N(0,1) 2x64, + tanh MLP
  run-level "paper_kw": PaperSOAP overrides {beta2, precondition_frequency, diag_small} (reconstruction variants)
--- Stage 46 docstring ---
Stage 46 core = Stage 45 core + generality arms for the (1+2mu) stability law:
  adam_moq            : torch Adam fed the MoQ gradient (1+mu) g_t - mu g_{t-1}   (c* = 38/(1+2mu))
  vyas_soap_b90       : Vyas SOAP with betas (0.9, 0.95)                          (c* = 38)
  vyas_soap_moq_b90   : the same + MoQ                                            (c* = 38/(1+2mu))
  run-level "width"   : hidden width of the MLP (default 128 = all earlier stages)
--- Stage 45 docstring ---
Stage 45 core = Stage 44 core + gated MoQ arms for Vyas SOAP (training of all Stage 44 arms unchanged):
  g_gated = g_t + mu * M * (g_t - g_{t-1}),  M elementwise in {0,1}
    gate "all"    : M = 1                        (== MoQ extrapolation (1+mu) g_t - mu g_{t-1})
    gate "shrink" : M = [g_t * (g_t - g_{t-1}) < 0]   extrapolate only coordinates whose gradient is shrinking
    gate "flip"   : M = [g_t * g_{t-1} < 0]           extrapolate only coordinates whose gradient flipped sign
--- Stage 44 docstring ---
Stage 44 core = Stage 42 core + curvature / stability diagnostics (read-only; training unchanged):
  * pde_loss_terms(): residual vs constraint (BC/IC, weighted exactly as in pde_loss) -> gradient conflict
  * Hessian sharpness (top / bottom eigenvalue) by HVP power iteration on the current training batch
  * Preconditioned sharpness: top eigenvalue of P^{-1/2} H P^{-1/2}, where P^{-1} is each optimizer's
    frozen update map per unit lr (Adam, Vyas SOAP [+MoQ], paper SOAP family)
--- Stage 42 docstring ---
Stage 42 core = Stage 40/41 core + diagnostic-only additions (training path unchanged):
  * loss_components(): PDE-residual / IC / BC terms on the current batch at each checkpoint
  * error_by_time(): relative L2 error in 10 time slices at the end (Burgers, Allen-Cahn)
--- Stage 40/41 docstring ---
Stage 40/41 core = Stage 39 core + per-run overrides of learning rate (lr) and MoQ
coefficient (mu), and long-horizon checkpoints. With lr=None and mu=None, behaviour is
bit-for-bit the Stage 39 behaviour (same defaults). Stage 39 master is left untouched.

--- original Stage 39 docstring ---
Stage 39 core: Paper-faithful SOAP+MoQ factorial test across 5 PDEs.

Single source of truth for the Stage 39 Kaggle notebook. The notebook writes
this file to disk and launches worker subprocesses that import it.

Design (preregistered in stage39/STAGE39_PROTOCOL.md):
  * PDE definitions, collocation schedule, loss weights, evaluation, network and
    Vyas SOAP are copied verbatim from Stage 35.2.1 (the parity-tested pipeline
    that produced the 150-run, 10-seed, 5000-step dataset).
  * NEW: PaperSOAP — the literal ICLR-2026 paper recurrence, Eqs. (2)-(5):
        G_moq = (1+mu) G_t - mu G_{t-1}                      (4)
        A <- b2 A + (1-b2) Gf Gf^T,  B <- b2 B + (1-b2) Gf^T Gf  (2), Gf = G_moq (paper sec 2.2)
        P = (A+lam I)^-1/2 G_moq (B+lam I)^-1/2              (3), refreshed every F steps
        V <- mu V - lr P ;  theta <- theta + V               (5)
    with two independent switches, giving a 2x2 factorial decomposition of MoQ:
        P0 = no extrapolation, no velocity   (paper-style "SOAP" baseline)
        P1 = velocity only (heavy ball)
        P2 = extrapolation only
        P3 = extrapolation + velocity        (paper's full SOAP+MoQ)
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from itertools import chain
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import scipy.io as sio
import torch
import torch.nn as nn
import torch.optim as optim

MU = 0.85
LR = 1e-3


# =============================================================================
# Network (verbatim Stage 35.2.1)
# =============================================================================
class PINNMLP(nn.Module):
    def __init__(self, in_dim: int = 2, out_dim: int = 1, width: int = 128, hidden_layers: int = 4):
        super().__init__()
        layers = [nn.Linear(in_dim, width), nn.Tanh()]
        for _ in range(hidden_layers - 1):
            layers.extend([nn.Linear(width, width), nn.Tanh()])
        layers.append(nn.Linear(width, out_dim))
        self.net = nn.Sequential(*layers)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.net(x)


class FourierPINN(nn.Module):
    """Fixed Fourier-feature embedding [cos(2 pi x B), sin(2 pi x B)], B ~ N(0, sigma^2) of shape (in_dim, n_feat), drawn
    from the global RNG at construction (so it is determined by the run seed) and stored as a buffer (not trained),
    followed by the Stage 35.2.1 tanh MLP."""

    def __init__(self, in_dim: int = 2, out_dim: int = 1, width: int = 128, hidden_layers: int = 4,
                 n_feat: int = 64, sigma: float = 1.0):
        super().__init__()
        self.register_buffer("B", torch.randn(in_dim, n_feat) * sigma)
        self.mlp = PINNMLP(2 * n_feat, out_dim, width, hidden_layers)

    def forward(self, x):
        z = (2.0 * math.pi) * (x @ self.B)
        return self.mlp(torch.cat([torch.cos(z), torch.sin(z)], dim=1))


def make_model(arch: str, out_dim: int, width: int):
    if arch == "mlp":
        return PINNMLP(2, out_dim, int(width), 4)
    if arch == "ff":
        return FourierPINN(2, out_dim, int(width), 4)
    raise ValueError(arch)


def set_seed(seed: int):
    import random
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)


# =============================================================================
# Vyas et al. SOAP (verbatim Stage 35.2.1 port of official SOAP; parity-tested)
# =============================================================================
class CanonicalSOAP(optim.Optimizer):
    def __init__(self, params, lr=1e-3, betas=(0.95, 0.95), shampoo_beta=-1.0, eps=1e-8,
                 weight_decay=0.0, precondition_frequency=10, max_precond_dim=10000,
                 merge_dims=False, precondition_1d=False, normalize_grads=False, correct_bias=True):
        defaults = dict(lr=lr, betas=betas, shampoo_beta=shampoo_beta, eps=eps, weight_decay=weight_decay,
                        precondition_frequency=precondition_frequency, max_precond_dim=max_precond_dim,
                        merge_dims=merge_dims, precondition_1d=precondition_1d,
                        normalize_grads=normalize_grads, correct_bias=correct_bias)
        super().__init__(params, defaults)

    def init_preconditioner(self, grad, state, precondition_frequency=10, shampoo_beta=0.95,
                            max_precond_dim=10000, precondition_1d=False, merge_dims=False):
        state["GG"] = []
        if grad.dim() == 1:
            if precondition_1d and grad.shape[0] <= max_precond_dim:
                state["GG"].append(torch.zeros(grad.shape[0], grad.shape[0], device=grad.device, dtype=grad.dtype))
            else:
                state["GG"].append([])
        else:
            for sh in grad.shape:
                if sh <= max_precond_dim:
                    state["GG"].append(torch.zeros(sh, sh, device=grad.device, dtype=grad.dtype))
                else:
                    state["GG"].append([])
        state["Q"] = None
        state["precondition_frequency"] = precondition_frequency
        state["shampoo_beta"] = shampoo_beta

    def project(self, grad, state, merge_dims=False, max_precond_dim=10000):
        original_shape = grad.shape
        for q in state["Q"]:
            if q is not None and len(q) > 0:
                grad = torch.tensordot(grad, q, dims=[[0], [0]])
            else:
                grad = torch.moveaxis(grad, 0, -1)
        return grad.reshape(original_shape)

    def project_back(self, grad, state, merge_dims=False, max_precond_dim=10000):
        original_shape = grad.shape
        for q in state["Q"]:
            if q is not None and len(q) > 0:
                grad = torch.tensordot(grad, q, dims=[[0], [1]])
            else:
                grad = torch.moveaxis(grad, 0, -1)
        return grad.reshape(original_shape)

    def get_orthogonal_matrix(self, mat):
        matrix = []
        for m in mat:
            if len(m) == 0:
                matrix.append([])
                continue
            m_float = m.data.float()
            try:
                _, Q = torch.linalg.eigh(m_float + 1e-30 * torch.eye(m_float.shape[0], device=m_float.device))
            except Exception:
                _, Q = torch.linalg.eigh(m_float.to(torch.float64) + 1e-30 * torch.eye(m_float.shape[0], device=m_float.device, dtype=torch.float64))
                Q = Q.to(m_float.dtype)
            Q = torch.flip(Q, [1])
            matrix.append(Q)
        return matrix

    def get_orthogonal_matrix_QR(self, state, max_precond_dim=10000, merge_dims=False):
        matrix, orth_matrix = [], []
        for m, o in zip(state["GG"], state["Q"]):
            if len(m) == 0:
                matrix.append([]); orth_matrix.append([])
                continue
            matrix.append(m.data.float()); orth_matrix.append(o.data.float())
        exp_avg_sq = state["exp_avg_sq"]
        final = []
        for ind, (m, o) in enumerate(zip(matrix, orth_matrix)):
            if len(m) == 0:
                final.append([])
                continue
            est_eig = torch.diag(o.T @ m @ o)
            sort_idx = torch.argsort(est_eig, descending=True)
            exp_avg_sq = exp_avg_sq.index_select(ind, sort_idx)
            o = o[:, sort_idx]
            Q, _ = torch.linalg.qr(m @ o)
            final.append(Q)
        state["exp_avg_sq"] = exp_avg_sq
        return final

    def update_preconditioner(self, grad, state, max_precond_dim=10000, merge_dims=False, precondition_1d=False):
        if state["Q"] is not None:
            state["exp_avg"] = self.project_back(state["exp_avg"], state)
        if grad.dim() == 1:
            if precondition_1d and grad.shape[0] <= max_precond_dim:
                state["GG"][0].lerp_(grad.unsqueeze(1) @ grad.unsqueeze(0), 1 - state["shampoo_beta"])
        else:
            for idx, sh in enumerate(grad.shape):
                if sh <= max_precond_dim:
                    outer = torch.tensordot(grad, grad, dims=[[*chain(range(idx), range(idx + 1, len(grad.shape)))]] * 2)
                    state["GG"][idx].lerp_(outer, 1 - state["shampoo_beta"])
        if state["Q"] is None:
            state["Q"] = self.get_orthogonal_matrix(state["GG"])
        elif state["step"] > 0 and state["step"] % state["precondition_frequency"] == 0:
            state["Q"] = self.get_orthogonal_matrix_QR(state, max_precond_dim, merge_dims)
        if state["step"] > 0:
            state["exp_avg"] = self.project(state["exp_avg"], state)

    @torch.no_grad()
    def step(self, closure=None):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                state = self.state[p]
                if "step" not in state:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(grad)
                    state["exp_avg_sq"] = torch.zeros_like(grad)
                if "Q" not in state:
                    s_beta = group["shampoo_beta"] if group["shampoo_beta"] >= 0 else group["betas"][1]
                    self.init_preconditioner(grad, state, precondition_frequency=group["precondition_frequency"],
                                             precondition_1d=group["precondition_1d"], shampoo_beta=s_beta,
                                             max_precond_dim=group["max_precond_dim"], merge_dims=group["merge_dims"])
                    self.update_preconditioner(grad, state, max_precond_dim=group["max_precond_dim"],
                                               merge_dims=group["merge_dims"], precondition_1d=group["precondition_1d"])
                    continue
                grad_projected = self.project(grad, state)
                exp_avg, exp_avg_sq = state["exp_avg"], state["exp_avg_sq"]
                beta1, beta2 = group["betas"]
                state["step"] += 1
                exp_avg.mul_(beta1).add_(grad_projected, alpha=(1.0 - beta1))
                exp_avg_sq.mul_(beta2).add_(grad_projected.square(), alpha=(1.0 - beta2))
                denom = exp_avg_sq.sqrt().add_(group["eps"])
                step_size = group["lr"]
                if group["correct_bias"]:
                    bias1 = 1.0 - beta1 ** (state["step"])
                    bias2 = 1.0 - beta2 ** (state["step"])
                    step_size = step_size * (bias2 ** 0.5) / bias1
                norm_grad = self.project_back(exp_avg / denom, state)
                p.add_(norm_grad, alpha=-step_size)
                if group["weight_decay"] > 0.0:
                    p.add_(p, alpha=(-group["lr"] * group["weight_decay"]))
                self.update_preconditioner(grad, state, max_precond_dim=group["max_precond_dim"],
                                           merge_dims=group["merge_dims"], precondition_1d=group["precondition_1d"])
        return None


class CanonicalSOAP_MoQ_Grad(CanonicalSOAP):
    """Verbatim Stage 35.2.1: Vyas SOAP fed the extrapolated gradient (no velocity)."""

    def __init__(self, params, mu: float = 0.85, **kwargs):
        super().__init__(params, **kwargs)
        self.mu = mu

    @torch.no_grad()
    def step(self, closure=None):
        orig = {}
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                raw_g = p.grad.clone()
                orig[p] = raw_g
                if "prev_raw_g" not in state:
                    state["prev_raw_g"] = torch.zeros_like(raw_g)
                if "step" in state and state["step"] > 0:
                    g_moq = (1.0 + self.mu) * raw_g - self.mu * state["prev_raw_g"]
                else:
                    g_moq = raw_g.clone()
                state["prev_raw_g"].copy_(raw_g)
                p.grad.copy_(g_moq)
        super().step()
        for p, g in orig.items():
            p.grad.copy_(g)
        return None


# =============================================================================
# NEW: PaperSOAP — literal ICLR-2026 Eqs. (2)-(5), factorial switches
# =============================================================================
class PaperSOAP(optim.Optimizer):
    """Literal reconstruction of the paper's SOAP-style optimizer.

    extrapolate: apply Eq. (4) MoQ gradient extrapolation.
    velocity:    apply Eq. (5) heavy-ball velocity with coefficient mu.
    Factors are accumulated from the same tensor passed to the preconditioner
    (G_moq when extrapolating), as stated in paper Sec. 2.2 lines 93-95.
    1-D tensors (biases) use the diagonal analogue of Eq. (3): g * (v + lam)^-1/2.
    No trace normalisation, clipping, or other safeguards (none in the paper).
    """

    def __init__(self, params, lr=LR, beta2=0.95, damping=1e-2, precondition_frequency=10,
                 mu=MU, extrapolate=True, velocity=True, diag_small: int = 0):
        defaults = dict(lr=lr, beta2=beta2, damping=damping, F=precondition_frequency,
                        mu=mu, extrapolate=extrapolate, velocity=velocity, diag_small=int(diag_small))
        super().__init__(params, defaults)
        self.last_aniso = float("nan")  # max_l cond(A_l+lam I)^1/2 * cond(B_l+lam I)^1/2
        self.last_gain = float("nan")  # max_l ||P_l|| / ||G_l|| over matrix tensors (telemetry)

    @staticmethod
    def _inv_sqrt(M: torch.Tensor, lam: float) -> torch.Tensor:
        M64 = M.to(torch.float64)
        I = torch.eye(M64.shape[0], device=M64.device, dtype=torch.float64)
        evals, evecs = torch.linalg.eigh(M64 + lam * I)
        evals = torch.clamp(evals, min=lam)
        # anisotropy of the inverse-root operator: sqrt(cond(A + lam I)); 1.0 == isotropic (SGD-like)
        aniso = float(torch.sqrt(evals.max() / evals.min()).item())
        return (evecs @ torch.diag(evals.rsqrt()) @ evecs.T).to(M.dtype), aniso

    @torch.no_grad()
    def step(self, closure=None, want_gain: bool = False):
        gains, anis = [], []
        for g in self.param_groups:
            lr, b2, lam, F, mu = g["lr"], g["beta2"], g["damping"], g["F"], g["mu"]
            ds = g["diag_small"]  # matrices with min(shape) <= ds use the diagonal fallback (0 = never)
            for p in g["params"]:
                if p.grad is None:
                    continue
                G = p.grad
                st = self.state[p]
                if not st:
                    st["step"] = 0
                    st["prev"] = None
                    st["V"] = torch.zeros_like(p)
                    if p.dim() >= 2 and min(p.shape) > ds:
                        st["A"] = torch.zeros(G.shape[0], G.shape[0], device=G.device, dtype=G.dtype)
                        st["B"] = torch.zeros(G.shape[1], G.shape[1], device=G.device, dtype=G.dtype)
                        st["iA"] = None
                        st["iB"] = None
                    else:
                        st["v"] = torch.zeros_like(p)
                st["step"] += 1
                k = st["step"]
                if g["extrapolate"] and st["prev"] is not None:
                    Gm = (1.0 + mu) * G - mu * st["prev"]
                else:
                    Gm = G.clone()
                st["prev"] = G.clone()
                if p.dim() >= 2 and min(p.shape) > ds:
                    st["A"].mul_(b2).addmm_(Gm, Gm.T, alpha=1.0 - b2)
                    st["B"].mul_(b2).addmm_(Gm.T, Gm, alpha=1.0 - b2)
                    if st["iA"] is None or k % F == 0:
                        st["iA"], aA = self._inv_sqrt(st["A"], lam)
                        st["iB"], aB = self._inv_sqrt(st["B"], lam)
                        st["aniso"] = aA * aB  # spectral spread of the Kronecker operator
                    if want_gain:
                        anis.append(st["aniso"])
                    P = st["iA"] @ Gm @ st["iB"]
                    if want_gain:
                        gains.append((torch.linalg.vector_norm(P) / (torch.linalg.vector_norm(Gm) + 1e-30)))
                else:
                    st["v"].mul_(b2).addcmul_(Gm, Gm, value=1.0 - b2)
                    P = Gm / torch.sqrt(st["v"] + lam)
                if g["velocity"]:
                    st["V"].mul_(mu).add_(P, alpha=-lr)
                    p.add_(st["V"])
                else:
                    p.add_(P, alpha=-lr)
        if want_gain and gains:
            self.last_gain = float(torch.stack(gains).max().item())
            self.last_aniso = float(max(anis))
        return None


PAPER_ARMS = {
    "P0_paper_soap": dict(extrapolate=False, velocity=False),
    # step-size-matched control: lr / (1 - mu) equals the asymptotic heavy-ball step of P1/P3
    "P0b_paper_soap_lr_matched": dict(extrapolate=False, velocity=False, lr=LR / (1.0 - MU)),
    "P1_paper_velocity_only": dict(extrapolate=False, velocity=True),
    "P2_paper_extrap_only": dict(extrapolate=True, velocity=False),
    "P3_paper_soap_moq": dict(extrapolate=True, velocity=True),
}
ALL_ARMS = ["adam", "vyas_soap", "vyas_soap_moq"] + list(PAPER_ARMS) + ["vyas_soap_moq_shrink", "vyas_soap_moq_flip", "vyas_soap_moq_allgate"]


def moq_gate(raw_g, prev, mu: float, gate: str):
    d = raw_g - prev
    if gate == "all":   # literal Eq. (4) form, bit-identical to CanonicalSOAP_MoQ_Grad
        return (1.0 + mu) * raw_g - mu * prev
    if gate == "shrink":
        return raw_g + mu * d * ((raw_g * d) < 0).to(raw_g.dtype)
    if gate == "flip":
        return raw_g + mu * d * ((raw_g * prev) < 0).to(raw_g.dtype)
    raise ValueError(gate)


class CanonicalSOAP_MoQ_Gated(CanonicalSOAP):
    """Vyas SOAP fed a gated MoQ gradient (same structure as CanonicalSOAP_MoQ_Grad; only the extrapolation differs)."""

    def __init__(self, params, mu: float = 0.85, gate: str = "shrink", **kwargs):
        super().__init__(params, **kwargs)
        self.mu, self.gate = mu, gate

    @torch.no_grad()
    def step(self, closure=None):
        orig = {}
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                raw_g = p.grad.clone()
                orig[p] = raw_g
                if "prev_raw_g" not in state:
                    state["prev_raw_g"] = torch.zeros_like(raw_g)
                if "step" in state and state["step"] > 0:
                    g_moq = moq_gate(raw_g, state["prev_raw_g"], self.mu, self.gate)
                else:
                    g_moq = raw_g.clone()
                state["prev_raw_g"].copy_(raw_g)
                p.grad.copy_(g_moq)
        super().step()
        for p, g in orig.items():
            p.grad.copy_(g)
        return None


class AdamMoQ(torch.optim.Adam):
    """torch Adam fed the MoQ-extrapolated gradient; same structure as CanonicalSOAP_MoQ_Grad (first step raw)."""

    def __init__(self, params, mu: float = 0.85, **kwargs):
        super().__init__(params, **kwargs)
        self.mu = mu
        self._prev = {}

    @torch.no_grad()
    def step(self, closure=None):
        orig = {}
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                raw_g = p.grad.clone()
                orig[p] = raw_g
                prev = self._prev.get(p)   # kept outside self.state: torch Adam initialises state only when empty
                if prev is not None:
                    g_moq = (1.0 + self.mu) * raw_g - self.mu * prev
                    prev.copy_(raw_g)
                else:
                    g_moq = raw_g.clone()
                    self._prev[p] = raw_g.clone()
                p.grad.copy_(g_moq)
        super().step()
        for p, g in orig.items():
            p.grad.copy_(g)
        return None


GATED_ARMS = {"vyas_soap_moq_shrink": "shrink", "vyas_soap_moq_flip": "flip", "vyas_soap_moq_allgate": "all"}


def make_optimizer(arm: str, params, damping: Optional[float] = None,
                   lr: Optional[float] = None, mu: Optional[float] = None, paper_kw: Optional[dict] = None,
                   beta1: Optional[float] = None):
    """lr/mu None -> Stage 39 defaults. An explicit lr overrides the arm's default lr
    (including P0b's lr/(1-mu)); mu applies to every MoQ/velocity mechanism of the arm."""
    mu = MU if mu is None else mu
    if paper_kw and arm not in PAPER_ARMS:
        raise ValueError("paper_kw only applies to the paper arms")
    if arm == "adam":
        return optim.Adam(params, lr=LR if lr is None else lr, betas=(0.9, 0.999))
    if arm == "vyas_soap":
        return CanonicalSOAP(params, lr=LR if lr is None else lr, betas=(0.95, 0.95), precondition_frequency=10)
    if arm == "vyas_soap_moq":
        return CanonicalSOAP_MoQ_Grad(params, lr=LR if lr is None else lr, betas=(0.95, 0.95),
                                      precondition_frequency=10, mu=mu)
    if arm == "adam_moq":
        return AdamMoQ(params, lr=LR if lr is None else lr, betas=(0.9, 0.999), mu=mu)
    if arm == "vyas_soap_b1x":   # 47D: SOAP with a run-level beta1 (stability-limit-matched control)
        assert beta1 is not None, "vyas_soap_b1x needs beta1"
        return CanonicalSOAP(params, lr=LR if lr is None else lr, betas=(float(beta1), 0.95), precondition_frequency=10)
    if arm == "adam_moq_b1x":    # 48C: Adam+MoQ with a run-level beta1 (new law settings)
        assert beta1 is not None, "adam_moq_b1x needs beta1"
        return AdamMoQ(params, lr=LR if lr is None else lr, betas=(float(beta1), 0.999), mu=mu)
    if arm == "vyas_soap_moq_b1x":   # 48C: SOAP+MoQ with a run-level beta1 (new law settings)
        assert beta1 is not None, "vyas_soap_moq_b1x needs beta1"
        return CanonicalSOAP_MoQ_Grad(params, lr=LR if lr is None else lr, betas=(float(beta1), 0.95),
                                      precondition_frequency=10, mu=mu)
    if arm == "vyas_soap_b90":
        return CanonicalSOAP(params, lr=LR if lr is None else lr, betas=(0.9, 0.95), precondition_frequency=10)
    if arm == "vyas_soap_moq_b90":
        return CanonicalSOAP_MoQ_Grad(params, lr=LR if lr is None else lr, betas=(0.9, 0.95),
                                      precondition_frequency=10, mu=mu)
    if arm in GATED_ARMS:
        return CanonicalSOAP_MoQ_Gated(params, lr=LR if lr is None else lr, betas=(0.95, 0.95),
                                       precondition_frequency=10, mu=mu, gate=GATED_ARMS[arm])
    if arm in PAPER_ARMS:
        assert damping is not None, "paper arms need a damping value"
        kw = dict(PAPER_ARMS[arm])
        default_lr = kw.pop("lr", LR)
        kw.update(paper_kw or {})
        return PaperSOAP(params, lr=default_lr if lr is None else lr, damping=damping, mu=mu, **kw)
    raise ValueError(arm)


def selftest_paper_soap(n_steps: int = 23, tol: float = 1e-10) -> float:
    """Checks PaperSOAP (all 4 switch combinations) against an independent,
    literal float64 implementation of paper Eqs. (2)-(5) on a 3x4 matrix + bias."""
    worst = 0.0
    for ex in (False, True):
        for ve in (False, True):
            torch.manual_seed(0)
            W = torch.randn(3, 4, dtype=torch.float64, requires_grad=True)
            bvec = torch.randn(3, dtype=torch.float64, requires_grad=True)
            opt = PaperSOAP([W, bvec], lr=0.05, damping=0.3, precondition_frequency=5, mu=MU,
                            extrapolate=ex, velocity=ve)
            Wr, br = W.detach().clone(), bvec.detach().clone()
            A = torch.zeros(3, 3, dtype=torch.float64); B = torch.zeros(4, 4, dtype=torch.float64)
            v = torch.zeros(3, dtype=torch.float64); VW = torch.zeros_like(Wr); Vb = torch.zeros_like(br)
            pW = pb = None; iA = iB = None
            gen = torch.Generator().manual_seed(1)
            def isq(M):
                e, Q = torch.linalg.eigh(M + 0.3 * torch.eye(M.shape[0], dtype=torch.float64))
                return Q @ torch.diag(e.clamp(min=0.3).rsqrt()) @ Q.T
            for k in range(1, n_steps + 1):
                X = torch.randn(4, 5, dtype=torch.float64, generator=gen)
                # gradients of a fixed quadratic-ish loss at the two (identical) iterates
                def grads(Wc, bc):
                    Wc = Wc.detach().clone().requires_grad_(True); bc = bc.detach().clone().requires_grad_(True)
                    L = (torch.tanh(Wc @ X + bc[:, None]) ** 2).sum()
                    return torch.autograd.grad(L, (Wc, bc))
                gW, gb = grads(W, bvec)
                W.grad, bvec.grad = gW.clone(), gb.clone()
                opt.step()
                rgW, rgb = grads(Wr, br)
                mW = (1 + MU) * rgW - MU * pW if (ex and pW is not None) else rgW.clone()
                mb = (1 + MU) * rgb - MU * pb if (ex and pb is not None) else rgb.clone()
                pW, pb = rgW.clone(), rgb.clone()
                A = 0.95 * A + 0.05 * mW @ mW.T; B = 0.95 * B + 0.05 * mW.T @ mW
                if iA is None or k % 5 == 0:
                    iA, iB = isq(A), isq(B)
                PW = iA @ mW @ iB
                v = 0.95 * v + 0.05 * mb * mb; Pb = mb / torch.sqrt(v + 0.3)
                if ve:
                    VW = MU * VW - 0.05 * PW; Vb = MU * Vb - 0.05 * Pb; Wr = Wr + VW; br = br + Vb
                else:
                    Wr = Wr - 0.05 * PW; br = br - 0.05 * Pb
                worst = max(worst, float((W.detach() - Wr).abs().max()), float((bvec.detach() - br).abs().max()))
    assert worst < tol, f"PaperSOAP self-test failed: max deviation {worst:.3e}"
    return worst


# =============================================================================
# PDEs (verbatim Stage 35.2.1 definitions)
# =============================================================================
PDES = ["poisson", "burgers", "kovasznay", "allen_cahn", "helmholtz"]
PDE_OUT_DIM = {"poisson": 1, "burgers": 1, "kovasznay": 3, "allen_cahn": 1, "helmholtz": 1, "kovasznay01": 3}
KOV_PDES = ("kovasznay", "kovasznay01")  # same equations; kovasznay01 = the source study's domain [0,1]^2
RE = 40.0
KOV_LAM = RE / 2.0 - math.sqrt((RE ** 2) / 4.0 + 4.0 * (math.pi ** 2))


def poisson_exact(x, y):
    return torch.sin(math.pi * x) * torch.sin(math.pi * y)


def poisson_source(pts):
    return 2.0 * (math.pi ** 2) * torch.sin(math.pi * pts[:, 0:1]) * torch.sin(math.pi * pts[:, 1:2])


def helmholtz_exact(xy):
    return torch.sin(math.pi * xy[:, 0:1]) * torch.sin(4.0 * math.pi * xy[:, 1:2])


def helmholtz_source(xy):
    return (17.0 * (math.pi ** 2) - 1.0) * helmholtz_exact(xy)


def kov_uvp(xy):
    x, y = xy[:, 0:1], xy[:, 1:2]
    u = 1.0 - torch.exp(KOV_LAM * x) * torch.cos(2.0 * math.pi * y)
    v = (KOV_LAM / (2.0 * math.pi)) * torch.exp(KOV_LAM * x) * torch.sin(2.0 * math.pi * y)
    p = 0.5 * (1.0 - torch.exp(2.0 * KOV_LAM * x))
    return torch.cat([u, v, p], dim=1)


def get_eval_data(pde: str, dev, burgers_mat: str, ac_mat: str):
    if pde in ("poisson", "helmholtz", "kovasznay", "kovasznay01"):
        lo_x, hi_x, lo_y, hi_y = {"poisson": (0, 1, 0, 1), "helmholtz": (-1, 1, -1, 1),
                                  "kovasznay": (-0.5, 1.0, -0.5, 1.5),
                                  "kovasznay01": (0.0, 1.0, 0.0, 1.0)}[pde]
        gx = torch.linspace(lo_x, hi_x, 128, device=dev)
        gy = torch.linspace(lo_y, hi_y, 128, device=dev)
        my, mx = torch.meshgrid(gy, gx, indexing="ij")
        pts = torch.stack([mx.flatten(), my.flatten()], dim=1)
        ref = {"poisson": lambda q: poisson_exact(q[:, 0:1], q[:, 1:2]),
               "helmholtz": helmholtz_exact, "kovasznay": kov_uvp, "kovasznay01": kov_uvp}[pde](pts)
        return pts, ref
    if pde == "burgers":
        mat = sio.loadmat(burgers_mat)
        x = torch.tensor(mat["x"].flatten(), dtype=torch.float32, device=dev)
        t = torch.tensor(mat["t"].flatten(), dtype=torch.float32, device=dev)
        us = torch.tensor(mat["usol"].T, dtype=torch.float32, device=dev)
        mt, mx = torch.meshgrid(t, x, indexing="ij")
        return torch.stack([mx.flatten(), mt.flatten()], dim=1), us.reshape(-1, 1)
    if pde == "allen_cahn":
        mat = sio.loadmat(ac_mat)
        x = torch.tensor(mat["x"].flatten(), dtype=torch.float32, device=dev)
        t = torch.tensor((mat["tt"] if "tt" in mat else mat["t"]).flatten(), dtype=torch.float32, device=dev)
        u = mat["usol"] if "usol" in mat else (mat["uu"] if "uu" in mat else mat["u"])
        u = torch.tensor(np.real(u), dtype=torch.float32, device=dev)
        mt, mx = torch.meshgrid(t, x, indexing="ij")
        return torch.stack([mx.flatten(), mt.flatten()], dim=1), u.flatten().unsqueeze(1)
    raise ValueError(pde)


def evaluate(pde, model, eval_data) -> Tuple[float, Optional[float], Optional[float]]:
    """Returns (primary, secondary, joint). Kovasznay: primary = velocity (u,v),
    secondary = pressure, joint = (u,v,p) concatenated (the paper's metric)."""
    pts, ref = eval_data
    with torch.no_grad():
        pred = model(pts)
        if pde in KOV_PDES:
            vel = float(torch.linalg.vector_norm(pred[:, :2] - ref[:, :2]) / torch.linalg.vector_norm(ref[:, :2]))
            pr = float(torch.linalg.vector_norm(pred[:, 2:] - ref[:, 2:]) / torch.linalg.vector_norm(ref[:, 2:]))
            jt = float(torch.linalg.vector_norm(pred - ref) / torch.linalg.vector_norm(ref))
            return vel, pr, jt
        return float(torch.linalg.vector_norm(pred - ref) / torch.linalg.vector_norm(ref)), None, None


def build_schedule(pde: str, total_steps: int, K: int, dev) -> List[Dict[str, torch.Tensor]]:
    sched = []
    n_pde, n_bc = 1024, 256
    cur = None
    for i in range(total_steps):
        if i % K == 0:
            if pde == "poisson":
                pc = torch.rand(n_pde, 2, device=dev)
                s = torch.rand(n_bc // 4, 1, device=dev)
                bc = torch.cat([torch.cat([s, torch.ones_like(s)], 1), torch.cat([s, torch.zeros_like(s)], 1),
                                torch.cat([torch.ones_like(s), s], 1), torch.cat([torch.zeros_like(s), s], 1)], 0)
                cur = {"xy_colloc": pc, "xy_bc": bc, "u_bc": torch.zeros(n_bc, 1, device=dev)}
            elif pde == "burgers":
                xc = torch.rand(n_pde, 1, device=dev) * 2 - 1
                tc = torch.rand(n_pde, 1, device=dev)
                xic = torch.rand(n_bc, 1, device=dev) * 2 - 1
                tb = torch.rand(n_bc // 2, 1, device=dev)
                cur = {"xt_colloc": torch.cat([xc, tc], 1),
                       "xt_ic": torch.cat([xic, torch.zeros_like(xic)], 1), "u_ic": -torch.sin(math.pi * xic),
                       "xt_bc": torch.cat([torch.cat([-torch.ones_like(tb), tb], 1), torch.cat([torch.ones_like(tb), tb], 1)], 0)}
            elif pde == "kovasznay":
                xc = torch.rand(n_pde, 1, device=dev) * 1.5 - 0.5
                yc = torch.rand(n_pde, 1, device=dev) * 2.0 - 0.5
                sx = torch.rand(n_bc // 4, 1, device=dev) * 1.5 - 0.5
                sy = torch.rand(n_bc // 4, 1, device=dev) * 2.0 - 0.5
                bc = torch.cat([torch.cat([sx, torch.full_like(sx, 1.5)], 1), torch.cat([sx, torch.full_like(sx, -0.5)], 1),
                                torch.cat([torch.full_like(sy, 1.0), sy], 1), torch.cat([torch.full_like(sy, -0.5), sy], 1)], 0)
                cur = {"xy_colloc": torch.cat([xc, yc], 1), "xy_bc": bc, "uvp_bc": kov_uvp(bc)}
            elif pde == "kovasznay01":
                xc = torch.rand(n_pde, 1, device=dev)
                yc = torch.rand(n_pde, 1, device=dev)
                sx = torch.rand(n_bc // 4, 1, device=dev)
                sy = torch.rand(n_bc // 4, 1, device=dev)
                bc = torch.cat([torch.cat([sx, torch.ones_like(sx)], 1), torch.cat([sx, torch.zeros_like(sx)], 1),
                                torch.cat([torch.ones_like(sy), sy], 1), torch.cat([torch.zeros_like(sy), sy], 1)], 0)
                cur = {"xy_colloc": torch.cat([xc, yc], 1), "xy_bc": bc, "uvp_bc": kov_uvp(bc)}
            elif pde == "allen_cahn":
                xc = torch.rand(n_pde, 1, device=dev) * 2 - 1
                tc = torch.rand(n_pde, 1, device=dev)
                xic = torch.rand(n_bc, 1, device=dev) * 2 - 1
                tb = torch.rand(n_bc, 1, device=dev)
                cur = {"xt_colloc": torch.cat([xc, tc], 1),
                       "xt_ic": torch.cat([xic, torch.zeros_like(xic)], 1), "u_ic": (xic ** 2) * torch.cos(math.pi * xic),
                       "xt_bc_l": torch.cat([-torch.ones_like(tb), tb], 1), "xt_bc_r": torch.cat([torch.ones_like(tb), tb], 1)}
            elif pde == "helmholtz":
                xy = torch.rand(n_pde, 2, device=dev) * 2 - 1
                s = torch.rand(n_bc // 4, 1, device=dev) * 2 - 1
                bc = torch.cat([torch.cat([s, torch.ones_like(s)], 1), torch.cat([s, -torch.ones_like(s)], 1),
                                torch.cat([torch.ones_like(s), s], 1), torch.cat([-torch.ones_like(s), s], 1)], 0)
                cur = {"xy_colloc": xy, "xy_bc": bc}
        sched.append(cur)
    return sched


def _d(y, x):
    return torch.autograd.grad(y, x, grad_outputs=torch.ones_like(y), create_graph=True)[0]


def pde_loss(pde: str, model, b, wc: float = 20.0) -> torch.Tensor:
    if pde in ("poisson", "helmholtz"):
        xy = b["xy_colloc"].clone().requires_grad_(True)
        u = model(xy)
        g = _d(u, xy)
        lap = _d(g[:, 0:1], xy)[:, 0:1] + _d(g[:, 1:2], xy)[:, 1:2]
        if pde == "poisson":
            r = -lap - poisson_source(xy)
            lb = torch.mean((model(b["xy_bc"]) - b["u_bc"]) ** 2)
        else:
            r = -(lap + 1.0 * u) - helmholtz_source(xy)
            lb = torch.mean(model(b["xy_bc"]) ** 2)
        return torch.mean(r ** 2) + wc * lb
    if pde == "burgers":
        xt = b["xt_colloc"].clone().requires_grad_(True)
        u = model(xt)
        g = _d(u, xt)
        ux, ut = g[:, 0:1], g[:, 1:2]
        uxx = _d(ux, xt)[:, 0:1]
        r = ut + u * ux - (0.01 / math.pi) * uxx
        return torch.mean(r ** 2) + wc * torch.mean((model(b["xt_ic"]) - b["u_ic"]) ** 2) + wc * torch.mean(model(b["xt_bc"]) ** 2)
    if pde in KOV_PDES:
        xy = b["xy_colloc"].clone().requires_grad_(True)
        o = model(xy)
        u, v, p = o[:, 0:1], o[:, 1:2], o[:, 2:3]
        gu, gv, gp = _d(u, xy), _d(v, xy), _d(p, xy)
        ux, uy, vx, vy = gu[:, 0:1], gu[:, 1:2], gv[:, 0:1], gv[:, 1:2]
        uxx, uyy = _d(ux, xy)[:, 0:1], _d(uy, xy)[:, 1:2]
        vxx, vyy = _d(vx, xy)[:, 0:1], _d(vy, xy)[:, 1:2]
        nu = 1.0 / RE
        ru = u * ux + v * uy + gp[:, 0:1] - nu * (uxx + uyy)
        rv = u * vx + v * vy + gp[:, 1:2] - nu * (vxx + vyy)
        rc = ux + vy
        return torch.mean(ru ** 2 + rv ** 2 + rc ** 2) + wc * torch.mean((model(b["xy_bc"]) - b["uvp_bc"]) ** 2)
    if pde == "allen_cahn":
        xt = b["xt_colloc"].clone().requires_grad_(True)
        u = model(xt)
        g = _d(u, xt)
        ux, ut = g[:, 0:1], g[:, 1:2]
        uxx = _d(ux, xt)[:, 0:1]
        r = ut - 0.0001 * uxx + 5.0 * u ** 3 - 5.0 * u
        xl = b["xt_bc_l"].clone().requires_grad_(True)
        xr = b["xt_bc_r"].clone().requires_grad_(True)
        ul, ur = model(xl), model(xr)
        lbc = torch.mean((ul - ur) ** 2) + torch.mean((_d(ul, xl)[:, 0:1] - _d(ur, xr)[:, 0:1]) ** 2)
        return torch.mean(r ** 2) + wc * torch.mean((model(b["xt_ic"]) - b["u_ic"]) ** 2) + wc * lbc
    raise ValueError(pde)


# =============================================================================
# One training run with mechanistic telemetry
# =============================================================================
@torch.enable_grad()
def loss_components(pde: str, model, b) -> Dict[str, float]:
    """Unweighted loss terms (same formulas as pde_loss, which uses weight 20 on IC/BC).
    Diagnostic only: never used for training."""
    if pde in ("poisson", "helmholtz"):
        xy = b["xy_colloc"].clone().requires_grad_(True)
        u = model(xy); g = _d(u, xy)
        lap = _d(g[:, 0:1], xy)[:, 0:1] + _d(g[:, 1:2], xy)[:, 1:2]
        if pde == "poisson":
            r = -lap - poisson_source(xy); lb = torch.mean((model(b["xy_bc"]) - b["u_bc"]) ** 2)
        else:
            r = -(lap + 1.0 * u) - helmholtz_source(xy); lb = torch.mean(model(b["xy_bc"]) ** 2)
        return {"residual": float(torch.mean(r ** 2)), "bc": float(lb)}
    if pde == "burgers":
        xt = b["xt_colloc"].clone().requires_grad_(True)
        u = model(xt); g = _d(u, xt); ux, ut = g[:, 0:1], g[:, 1:2]; uxx = _d(ux, xt)[:, 0:1]
        r = ut + u * ux - (0.01 / math.pi) * uxx
        return {"residual": float(torch.mean(r ** 2)), "ic": float(torch.mean((model(b["xt_ic"]) - b["u_ic"]) ** 2)),
                "bc": float(torch.mean(model(b["xt_bc"]) ** 2))}
    if pde in KOV_PDES:
        xy = b["xy_colloc"].clone().requires_grad_(True)
        o = model(xy); u, v, p = o[:, 0:1], o[:, 1:2], o[:, 2:3]
        gu, gv, gp = _d(u, xy), _d(v, xy), _d(p, xy)
        ux, uy, vx, vy = gu[:, 0:1], gu[:, 1:2], gv[:, 0:1], gv[:, 1:2]
        uxx, uyy, vxx, vyy = _d(ux, xy)[:, 0:1], _d(uy, xy)[:, 1:2], _d(vx, xy)[:, 0:1], _d(vy, xy)[:, 1:2]
        nu = 1.0 / RE
        ru = u * ux + v * uy + gp[:, 0:1] - nu * (uxx + uyy); rv = u * vx + v * vy + gp[:, 1:2] - nu * (vxx + vyy)
        return {"residual": float(torch.mean(ru ** 2 + rv ** 2)), "continuity": float(torch.mean((ux + vy) ** 2)),
                "bc": float(torch.mean((model(b["xy_bc"]) - b["uvp_bc"]) ** 2))}
    if pde == "allen_cahn":
        xt = b["xt_colloc"].clone().requires_grad_(True)
        u = model(xt); g = _d(u, xt); ux, ut = g[:, 0:1], g[:, 1:2]; uxx = _d(ux, xt)[:, 0:1]
        r = ut - 0.0001 * uxx + 5.0 * u ** 3 - 5.0 * u
        xl = b["xt_bc_l"].clone().requires_grad_(True); xr = b["xt_bc_r"].clone().requires_grad_(True)
        ul, ur = model(xl), model(xr)
        return {"residual": float(torch.mean(r ** 2)), "ic": float(torch.mean((model(b["xt_ic"]) - b["u_ic"]) ** 2)),
                "bc_periodic_u": float(torch.mean((ul - ur) ** 2)),
                "bc_periodic_ux": float(torch.mean((_d(ul, xl)[:, 0:1] - _d(ur, xr)[:, 0:1]) ** 2))}
    raise ValueError(pde)


def error_by_time(pde: str, model, eval_data, n_bins: int = 10) -> Optional[List[float]]:
    """Relative L2 error in n_bins equal time slices (time-dependent PDEs only)."""
    if pde not in ("burgers", "allen_cahn"):
        return None
    pts, ref = eval_data
    with torch.no_grad():
        pred = model(pts)
    t = pts[:, 1]
    edges = torch.linspace(float(t.min()), float(t.max()) + 1e-9, n_bins + 1, device=t.device)
    out = []
    for i in range(n_bins):
        m = (t >= edges[i]) & (t < edges[i + 1])
        out.append(float(torch.linalg.vector_norm(pred[m] - ref[m]) / (torch.linalg.vector_norm(ref[m]) + 1e-12)))
    return out


# =============================================================================
# Stage 44: curvature / stability diagnostics (read-only; never touches params, .grad or global RNG)
# =============================================================================
def pde_loss_terms(pde: str, model, b, wc: float = 20.0):
    """(residual_term, constraint_term), constraint already weighted (x wc, default 20) so that
    residual_term + constraint_term == pde_loss(pde, model, b) (checked in selftest_hessian)."""
    if pde in ("poisson", "helmholtz"):
        xy = b["xy_colloc"].clone().requires_grad_(True)
        u = model(xy); g = _d(u, xy)
        lap = _d(g[:, 0:1], xy)[:, 0:1] + _d(g[:, 1:2], xy)[:, 1:2]
        if pde == "poisson":
            r = -lap - poisson_source(xy); lb = torch.mean((model(b["xy_bc"]) - b["u_bc"]) ** 2)
        else:
            r = -(lap + 1.0 * u) - helmholtz_source(xy); lb = torch.mean(model(b["xy_bc"]) ** 2)
        return torch.mean(r ** 2), wc * lb
    if pde == "burgers":
        xt = b["xt_colloc"].clone().requires_grad_(True)
        u = model(xt); g = _d(u, xt); ux, ut = g[:, 0:1], g[:, 1:2]; uxx = _d(ux, xt)[:, 0:1]
        r = ut + u * ux - (0.01 / math.pi) * uxx
        return torch.mean(r ** 2), wc * torch.mean((model(b["xt_ic"]) - b["u_ic"]) ** 2) + wc * torch.mean(model(b["xt_bc"]) ** 2)
    if pde in KOV_PDES:
        xy = b["xy_colloc"].clone().requires_grad_(True)
        o = model(xy); u, v, p = o[:, 0:1], o[:, 1:2], o[:, 2:3]
        gu, gv, gp = _d(u, xy), _d(v, xy), _d(p, xy)
        ux, uy, vx, vy = gu[:, 0:1], gu[:, 1:2], gv[:, 0:1], gv[:, 1:2]
        uxx, uyy, vxx, vyy = _d(ux, xy)[:, 0:1], _d(uy, xy)[:, 1:2], _d(vx, xy)[:, 0:1], _d(vy, xy)[:, 1:2]
        nu = 1.0 / RE
        ru = u * ux + v * uy + gp[:, 0:1] - nu * (uxx + uyy); rv = u * vx + v * vy + gp[:, 1:2] - nu * (vxx + vyy)
        rc = ux + vy
        return torch.mean(ru ** 2 + rv ** 2 + rc ** 2), wc * torch.mean((model(b["xy_bc"]) - b["uvp_bc"]) ** 2)
    if pde == "allen_cahn":
        xt = b["xt_colloc"].clone().requires_grad_(True)
        u = model(xt); g = _d(u, xt); ux, ut = g[:, 0:1], g[:, 1:2]; uxx = _d(ux, xt)[:, 0:1]
        r = ut - 0.0001 * uxx + 5.0 * u ** 3 - 5.0 * u
        xl = b["xt_bc_l"].clone().requires_grad_(True); xr = b["xt_bc_r"].clone().requires_grad_(True)
        ul, ur = model(xl), model(xr)
        lbc = torch.mean((ul - ur) ** 2) + torch.mean((_d(ul, xl)[:, 0:1] - _d(ur, xr)[:, 0:1]) ** 2)
        return torch.mean(r ** 2), wc * torch.mean((model(b["xt_ic"]) - b["u_ic"]) ** 2) + wc * lbc
    raise ValueError(pde)


def _grad0(out, params, **kw):
    """autograd.grad that returns zeros for parameters the output does not depend on (e.g. the output bias
    does not enter a Laplacian residual)."""
    gs = torch.autograd.grad(out, params, allow_unused=True, **kw)
    return [torch.zeros_like(p) if g is None else g for g, p in zip(gs, params)]


def _vdot(a, b):
    return sum((x * y).sum() for x, y in zip(a, b))


def _vnorm(a):
    return torch.sqrt(_vdot(a, a))


def _sym_sqrt(M: torch.Tensor) -> torch.Tensor:
    e, V = torch.linalg.eigh(M.to(torch.float64))
    return (V @ torch.diag(e.clamp(min=0.0).sqrt()) @ V.T).to(M.dtype)


def make_precond_sqrt(opt, params):
    """f(vecs) = P^{-1/2} vecs, with P^{-1} the optimizer's frozen update map per unit lr
    (momentum / extrapolation dynamics are handled by the stability threshold, not here):
      Adam:       dtheta = -(lr/bc1) P^{-1} m,  P^{-1} = diag(1/(sqrt(v/bc2)+eps))
      Vyas SOAP:  dtheta = -(lr/bc1) P^{-1} m,  P^{-1} = sqrt(bc2) Q diag(1/(sqrt(v)+eps)) Q^T  (eigenbasis)
      PaperSOAP:  P^{-1} X = iA X iB (matrices);  x / sqrt(v + lam) (vectors)
    Verified against the optimizers' real updates in selftest_precond()."""
    fns = []
    if isinstance(opt, torch.optim.Adam):
        g = opt.param_groups[0]; b2 = g["betas"][1]; eps = g["eps"]
        for p in params:
            st = opt.state[p]; t = float(st["step"])
            s = (1.0 / ((st["exp_avg_sq"] / (1 - b2 ** t)).sqrt() + eps)).sqrt()
            fns.append(lambda x, s=s: x * s)
    elif isinstance(opt, CanonicalSOAP):
        g = opt.param_groups[0]; b2 = g["betas"][1]; eps = g["eps"]
        for p in params:
            st = opt.state[p]; bc2 = 1 - b2 ** st["step"]
            s = (1.0 / (st["exp_avg_sq"].sqrt() + eps)).sqrt() * (bc2 ** 0.25)
            fns.append(lambda x, st=st, s=s: opt.project_back(opt.project(x, st) * s, st))
    elif isinstance(opt, PaperSOAP):
        lam = opt.param_groups[0]["damping"]
        ds = opt.param_groups[0].get("diag_small", 0)
        for p in params:
            st = opt.state[p]
            if p.dim() >= 2 and min(p.shape) > ds:
                rA, rB = _sym_sqrt(st["iA"]), _sym_sqrt(st["iB"])
                fns.append(lambda x, rA=rA, rB=rB: rA @ x @ rB)
            else:
                s = (st["v"] + lam).pow(-0.25)
                fns.append(lambda x, s=s: x * s)
    else:
        raise TypeError(type(opt))
    return lambda vecs: [f(x) for f, x in zip(fns, vecs)]


def _power(op, like, iters, gen):
    """Rayleigh-quotient power iteration for the dominant (largest |.|) eigenvalue of a symmetric op.
    Returns (eigenvalue estimate, relative change over the last iteration)."""
    v = [torch.randn(x.shape, generator=gen, device=x.device, dtype=x.dtype) for x in like]
    n = _vnorm(v); v = [x / n for x in v]
    lam, lam_prev = float("nan"), float("nan")
    for _ in range(iters):
        w = op(v)
        lam_prev, lam = lam, float(_vdot(v, w))
        n = _vnorm(w)
        if not torch.isfinite(n) or float(n) == 0.0:
            return float("nan"), float("nan")
        v = [x / n for x in w]
    return lam, abs(lam - lam_prev) / (abs(lam) + 1e-30)


def _extremes(op, like, iters, gen):
    """(top eigenvalue, bottom eigenvalue, worst convergence) of a symmetric op: power iteration gives the
    dominant eigenvalue l1; power iteration on (op - l1 I) then gives the other end of the spectrum."""
    l1, c1 = _power(op, like, iters, gen)
    if not math.isfinite(l1):
        return float("nan"), float("nan"), float("nan")
    shifted = lambda v: [a - l1 * b for a, b in zip(op(v), v)]
    l2s, c2 = _power(shifted, like, iters, gen)
    l2 = l2s + l1
    return max(l1, l2), min(l1, l2), max(c1, c2)


def curvature_diagnostics(pde, model, opt, batch, iters=15, seed=0, wc: float = 20.0) -> Dict[str, float]:
    params = [p for p in model.parameters()]
    gen = torch.Generator(device=params[0].device); gen.manual_seed(1234567 + seed)
    res, con = pde_loss_terms(pde, model, batch, wc)
    g_res = _grad0(res, params, retain_graph=True)
    g_con = _grad0(con, params, retain_graph=True)
    nr, nc = _vnorm(g_res), _vnorm(g_con)
    out = {"loss_res": float(res), "loss_con": float(con), "grad_res_norm": float(nr), "grad_con_norm": float(nc),
           "cos_res_con": float(_vdot(g_res, g_con) / (nr * nc + 1e-30))}
    grads = torch.autograd.grad(res + con, params, create_graph=True)
    hvp = lambda vecs: [h.detach() for h in _grad0(grads, params, grad_outputs=vecs, retain_graph=True)]
    out["h_top"], out["h_bottom"], out["h_conv"] = _extremes(hvp, params, iters, gen)
    Ph = make_precond_sqrt(opt, params)
    S = lambda vecs: Ph(hvp(Ph(vecs)))
    out["pc_top"], out["pc_bottom"], out["pc_conv"] = _extremes(S, params, iters, gen)
    return out


def measure_R(pde, model, opt, batch, cstar: float, iters: int = 15, seed: int = 0, wc: float = 20.0) -> float:
    """47D controller measurement: R = lr * lambda_max(P^-1/2 H P^-1/2) / c* on the current batch (two-sided power iteration,
    same operator and generator seeding as curvature_diagnostics; read-only: never touches params, .grad or global RNG)."""
    params = [p for p in model.parameters()]
    gen = torch.Generator(device=params[0].device); gen.manual_seed(1234567 + seed)
    res, con = pde_loss_terms(pde, model, batch, wc)
    grads = torch.autograd.grad(res + con, params, create_graph=True)
    hvp = lambda vecs: [h.detach() for h in _grad0(grads, params, grad_outputs=vecs, retain_graph=True)]
    Ph = make_precond_sqrt(opt, params)
    top, _, _ = _extremes(lambda v: Ph(hvp(Ph(v))), params, iters, gen)   # top eigenvalue, as pc_top in diagnostics
    return opt.param_groups[0]["lr"] * top / cstar


def selftest_precond(dev=None, tol=1e-9) -> Dict[str, float]:
    """make_precond_sqrt must reproduce each optimizer's actual parameter update:
    Adam / Vyas SOAP: dtheta == -(lr/bc1) P^{-1}(m in parameter space);  PaperSOAP P0: dtheta == -lr P^{-1}(G)."""
    dev = dev or torch.device("cpu")
    out = {}
    for arm in ["adam", "vyas_soap", "P0_paper_soap"]:
        torch.manual_seed(3)
        # float64 gives an exact check; Vyas SOAP casts its eigenbases to float32 internally (as the official
        # code does), so it is checked in float32 with a looser tolerance (formula errors would be >= 30%).
        dt = torch.float32 if arm == "vyas_soap" else torch.float64
        arm_tol = 2e-2 if arm == "vyas_soap" else tol  # float32 rounding differs by platform (local 6e-4, Kaggle 2.4e-3)
        net = nn.Sequential(nn.Linear(3, 6), nn.Tanh(), nn.Linear(6, 4)).to(dev).to(dt)
        opt = make_optimizer(arm, net.parameters(), 0.3 if arm.startswith("P") else None)
        X = torch.randn(32, 3, device=dev, dtype=dt)
        worst = 0.0
        for k in range(1, 14):
            opt.zero_grad()
            ((net(X) ** 2).mean() + net(X * 0.5).sum() * 0.01).backward()
            before = [q.detach().clone() for q in net.parameters()]
            grads = [q.grad.detach().clone() for q in net.parameters()]
            opt.step()
            # SOAP: skip the warm-up step and refresh steps (moments are re-projected after the update there)
            if k < 3 or (arm == "vyas_soap" and opt.state[next(net.parameters())]["step"] % 10 == 0):
                continue
            params = list(net.parameters())
            Ph = make_precond_sqrt(opt, params)
            Pinv = lambda v: Ph(Ph(v))
            lr = opt.param_groups[0]["lr"]
            b1 = opt.param_groups[0]["betas"][0] if arm != "P0_paper_soap" else None
            if arm == "adam":
                m = [opt.state[q]["exp_avg"] for q in params]
                pred = [-(lr / (1 - b1 ** float(opt.state[q]["step"]))) * x for q, x in zip(params, Pinv(m))]
            elif arm == "vyas_soap":
                m = [opt.project_back(opt.state[q]["exp_avg"], opt.state[q]) for q in params]
                pred = [-(lr / (1 - b1 ** opt.state[q]["step"])) * x for q, x in zip(params, Pinv(m))]
            else:
                pred = [-lr * x for x in Pinv(grads)]
            for q, b0, pr in zip(params, before, pred):
                worst = max(worst, float(((q.detach() - b0) - pr).abs().max() / (pr.abs().max() + 1e-12)))
        out[arm] = worst
        assert worst < arm_tol, f"precond self-test failed for {arm}: rel dev {worst:.2e}"
    return out


def selftest_hessian(tol=2e-3) -> Dict[str, float]:
    """Power-iteration extremes vs dense eigen-decomposition on a tiny float64 PINN (Poisson loss),
    raw Hessian and Adam-preconditioned Hessian; also checks residual+constraint == pde_loss."""
    torch.manual_seed(0)
    net = nn.Sequential(nn.Linear(2, 5), nn.Tanh(), nn.Linear(5, 5), nn.Tanh(), nn.Linear(5, 1)).double()
    xy = torch.rand(64, 2, dtype=torch.float64)
    b = {"xy_colloc": xy, "xy_bc": torch.rand(16, 2, dtype=torch.float64), "u_bc": torch.zeros(16, 1, dtype=torch.float64)}
    opt = make_optimizer("adam", net.parameters())
    for _ in range(5):
        opt.zero_grad(); pde_loss("poisson", net, b).backward(); opt.step()
    params = list(net.parameters()); n = sum(q.numel() for q in params)

    def unflat(x):
        out, i = [], 0
        for q in params:
            out.append(x[i:i + q.numel()].view_as(q)); i += q.numel()
        return out
    res, con = pde_loss_terms("poisson", net, b)
    grads = torch.autograd.grad(res + con, params, create_graph=True)
    hvp = lambda vecs: [h.detach() for h in _grad0(grads, params, grad_outputs=vecs, retain_graph=True)]
    flat = lambda vs: torch.cat([v.reshape(-1) for v in vs])
    I = torch.eye(n, dtype=torch.float64)
    H = torch.stack([flat(hvp(unflat(e))) for e in I])
    Ph = make_precond_sqrt(opt, params)
    Pm = torch.stack([flat(Ph(unflat(e))) for e in I])
    ev_h = torch.linalg.eigvalsh((H + H.T) / 2)
    S = Pm @ H @ Pm.T
    ev_s = torch.linalg.eigvalsh((S + S.T) / 2)
    gen = torch.Generator(); gen.manual_seed(1)
    t1, b1, _ = _extremes(hvp, params, 600, gen)
    t2, b2, _ = _extremes(lambda v: Ph(hvp(Ph(v))), params, 600, gen)
    scale_h = max(abs(float(ev_h[0])), abs(float(ev_h[-1])))
    errs = {"h_top_rel": abs(t1 - float(ev_h[-1])) / scale_h, "h_bottom_rel": abs(b1 - float(ev_h[0])) / scale_h,
            "pc_top_rel": abs(t2 - float(ev_s[-1])) / max(abs(float(ev_s[0])), abs(float(ev_s[-1]))),
            "loss_terms_sum_abs": float(abs(res + con - pde_loss("poisson", net, b)))}
    assert errs["h_top_rel"] < tol and errs["pc_top_rel"] < tol and errs["loss_terms_sum_abs"] < 1e-10, errs
    return errs


CHECKPOINTS = [0, 100, 250, 500, 1000, 2000, 3000, 4000, 5000, 7500, 10000, 15000, 20000]


def _flat_grad(model):
    return torch.cat([p.grad.reshape(-1) for p in model.parameters() if p.grad is not None])


def run_one(pde: str, arm: str, seed: int, steps: int, K: int, damping: Optional[float],
            dev, eval_data, telemetry_every: int = 50, lr: Optional[float] = None,
            mu: Optional[float] = None, diag_steps: Optional[List[int]] = None,
            diag_iters: int = 15, width: int = 128, wc: float = 20.0, arch: str = "mlp",
            paper_kw: Optional[dict] = None, beta1: Optional[float] = None, switch: Optional[dict] = None,
            adaptive: Optional[dict] = None) -> Dict[str, Any]:
    """Seeding protocol (verbatim Stage 35.2.1): set_seed(seed) -> model -> schedule.
    Identical init and identical collocation schedule across arms for a given seed."""
    set_seed(seed)
    model = make_model(arch, PDE_OUT_DIM[pde], width).to(dev)
    n_params = sum(q.numel() for q in model.parameters())
    opt = make_optimizer(arm, model.parameters(), damping, lr=lr, mu=mu, paper_kw=paper_kw, beta1=beta1)
    ad_trace, ad_frozen, ad_freeze_step, ctrl_secs = [], False, None, 0.0
    mu_tel = MU if mu is None else mu  # extrapolation coefficient used in geometry telemetry
    sched = build_schedule(pde, steps, K, dev)
    ckpts = sorted(set([c for c in CHECKPOINTS if c <= steps] + [steps]))
    curve = {}
    comps = {}
    e0 = evaluate(pde, model, eval_data)
    curve[0] = e0[0]
    tel = []
    diag = []
    diag_set = set(diag_steps or [])
    diag_secs = 0.0
    prev_g = None
    status, fail_step = "OK", None
    t0 = time.time()
    for st in range(1, steps + 1):
        if switch is not None and st == int(switch["at"]) + 1:   # 47D: change mu and/or lr after step "at"
            if "mu" in switch:
                assert hasattr(opt, "mu"), "mu switch needs an extrapolating optimizer"
                opt.mu = float(switch["mu"]); mu_tel = float(switch["mu"])
            if "lr_factor" in switch:
                for grp in opt.param_groups:
                    grp["lr"] = grp["lr"] * float(switch["lr_factor"])
        opt.zero_grad(set_to_none=False)
        loss = pde_loss(pde, model, sched[st - 1], wc)
        loss.backward()
        g = _flat_grad(model)
        do_tel = (st % telemetry_every == 1 and st > 1) or (st % telemetry_every == 0)
        # Telemetry at st%50 in {0,1}; with K=20, (st-1)%K==0 marks a fresh-batch step. Tagged explicitly.
        if do_tel and prev_g is not None:
            theta_before = torch.cat([p.detach().reshape(-1) for p in model.parameters()])
            gn = torch.linalg.vector_norm(g)
            pn = torch.linalg.vector_norm(prev_g)
            gm = (1 + mu_tel) * g - mu_tel * prev_g
            gmn = torch.linalg.vector_norm(gm)
            rec = {
                "step": st,
                "batch_boundary": int((st - 1) % K == 0),
                "loss": loss.detach(),
                "grad_norm": gn,
                "cos_lag1": torch.dot(g, prev_g) / (gn * pn + 1e-30),
                "moq_norm_ratio": gmn / (gn + 1e-30),
                "cos_moq_raw": torch.dot(gm, g) / (gmn * gn + 1e-30),
            }
        if isinstance(opt, PaperSOAP):
            opt.step(want_gain=do_tel)
        else:
            opt.step()
        if do_tel and prev_g is not None:
            theta_after = torch.cat([p.detach().reshape(-1) for p in model.parameters()])
            rec["update_norm"] = torch.linalg.vector_norm(theta_after - theta_before)
            rec = {k: (float(v.item()) if torch.is_tensor(v) else v) for k, v in rec.items()}
            if isinstance(opt, PaperSOAP):
                rec["precond_gain_max"] = opt.last_gain
                rec["precond_aniso_max"] = opt.last_aniso
            tel.append(rec)
            if not (math.isfinite(rec["loss"]) and math.isfinite(rec["update_norm"])):
                status, fail_step = "NON_FINITE", st
                break
            if rec["loss"] > 1e8:
                status, fail_step = "LOSS_BLOWUP", st
                break
        prev_g = g.detach().clone()
        if st in ckpts:
            e = evaluate(pde, model, eval_data)
            curve[st] = e[0]
            try:
                comps[st] = loss_components(pde, model, sched[st - 1])
            except Exception as exc:  # diagnostics must never kill a run
                comps[st] = {"error": repr(exc)[:200]}
            if not math.isfinite(e[0]):
                status, fail_step = "NON_FINITE", st
                break
        if st in diag_set:
            t_d = time.time()
            try:
                d = curvature_diagnostics(pde, model, opt, sched[st - 1], iters=diag_iters, seed=seed * 100003 + st, wc=wc)
            except Exception as exc:  # diagnostics must never kill a run
                d = {"error": repr(exc)[:200]}
            d["step"] = st
            d["lr_used"] = opt.param_groups[0]["lr"]
            diag.append(d)
            diag_secs += time.time() - t_d
        if adaptive is not None and not ad_frozen and st % int(adaptive["every"]) == 0:
            t_c = time.time()
            try:
                Rm = measure_R(pde, model, opt, sched[st - 1], float(adaptive["cstar"]), int(adaptive.get("iters", 15)),
                               seed * 100003 + st, wc)
            except Exception:  # a failed measurement never kills a run; the lr is left unchanged
                Rm = float("nan")
            ad_trace.append({"step": st, "lr": opt.param_groups[0]["lr"], "R": Rm})
            if math.isfinite(Rm):
                if Rm < float(adaptive["lo"]):
                    for grp in opt.param_groups:
                        grp["lr"] = grp["lr"] * float(adaptive["factor"])
                elif Rm >= float(adaptive["hi"]):
                    ad_frozen, ad_freeze_step = True, st
            ctrl_secs += time.time() - t_c
    final = evaluate(pde, model, eval_data) if status == "OK" else (float("nan"), None, None)
    if status == "OK" and not math.isfinite(final[0]):
        status, fail_step = "NON_FINITE", steps
    return {
        "pde": pde, "arm": arm, "seed": seed, "steps": steps, "K": K, "damping": damping,
        "lr": lr, "mu": mu,
        "status": status, "fail_step": fail_step,
        "rel_l2": final[0], "secondary_l2": final[1], "joint_uvp_l2": final[2],
        "curve": {str(k): v for k, v in curve.items()}, "telemetry": tel,
        "loss_components": {str(k): v for k, v in comps.items()},
        "error_by_time": error_by_time(pde, model, eval_data) if status == "OK" else None,
        "curvature": diag, "diag_secs": round(diag_secs, 2), "n_params": n_params,
        "wc": wc, "arch": arch, "paper_kw": paper_kw, "beta1": beta1, "switch": switch, "adaptive": adaptive,
        "adaptive_trace": ad_trace, "adaptive_freeze_step": ad_freeze_step, "ctrl_secs": round(ctrl_secs, 2),
        "lr_final": opt.param_groups[0]["lr"],
        "secs": round(time.time() - t0, 2),
        "device": str(torch.cuda.get_device_name(0)) if torch.cuda.is_available() else "cpu",
        "torch": torch.__version__,
    }


# =============================================================================
# Worker entry point: python stage47_core.py <runlist.json> <worker_id> <n_workers> <out_dir/results_w<id>.jsonl>
# =============================================================================
def _done_keys(path: Path):
    """Keys already completed by ANY worker (resume support). Each worker writes
    its own results_w<i>.jsonl so concurrent appends never interleave."""
    keys = set()
    for f in path.parent.glob("results_w*.jsonl"):
        for line in f.read_text().splitlines():
            try:
                keys.add(json.loads(line)["key"])
            except Exception:
                pass  # a truncated last line from a killed session is simply re-run
    return keys


def worker_main(runlist_path: str, wid: int, nw: int, out_path: str):
    cfg = json.loads(Path(runlist_path).read_text())
    runs = cfg["runs"]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(out_path)
    done = _done_keys(out)
    cache = {}
    for i, r in enumerate(runs):
        if i % nw != wid or r["key"] in done:
            continue
        if r["pde"] not in cache:
            cache[r["pde"]] = get_eval_data(r["pde"], dev, cfg["burgers_mat"], cfg["ac_mat"])
        try:
            res = run_one(r["pde"], r["arm"], r["seed"], r["steps"], r["K"], r.get("damping"), dev, cache[r["pde"]],
                          lr=r.get("lr"), mu=r.get("mu"), diag_steps=r.get("diag_steps"),
                          diag_iters=r.get("diag_iters", 15), width=r.get("width", 128),
                          wc=r.get("wc", 20.0), arch=r.get("arch", "mlp"), paper_kw=r.get("paper_kw"),
                          beta1=r.get("beta1"), switch=r.get("switch"), adaptive=r.get("adaptive"))
        except Exception as exc:  # record, never silently drop
            res = {"pde": r["pde"], "arm": r["arm"], "seed": r["seed"], "steps": r["steps"], "K": r["K"],
                   "damping": r.get("damping"), "lr": r.get("lr"), "mu": r.get("mu"), "status": "EXCEPTION", "error": repr(exc)[:500],
                   "rel_l2": float("nan")}
        res["key"] = r["key"]
        res["phase"] = r["phase"]
        res["width"] = r.get("width", 128)
        for f in ("wc", "arch", "paper_kw", "variant", "beta1", "switch", "adaptive"):
            res[f] = r.get(f, {"wc": 20.0, "arch": "mlp"}.get(f))
        with out.open("a") as f:
            f.write(json.dumps(res) + "\n")
        print(f"[w{wid}] {r['key']}: {res['status']} rel_l2={res.get('rel_l2')} ({res.get('secs')}s)", flush=True)


def selftest_stage48(steps: int = 25) -> Dict[str, float]:
    """adam_moq_b1x(beta1 0.9) == adam_moq and vyas_soap_moq_b1x(beta1 0.95) == vyas_soap_moq, bit-for-bit, for two mu;
    and beta1 is actually applied (a different beta1 gives a different trajectory)."""
    def traj(make):
        torch.manual_seed(3)
        net = nn.Sequential(nn.Linear(2, 8), nn.Tanh(), nn.Linear(8, 8), nn.Tanh(), nn.Linear(8, 1)); X = torch.randn(64, 2)
        opt = make(net.parameters())
        for _ in range(steps):
            opt.zero_grad(); (torch.sin(net(X)) ** 2).mean().backward(); opt.step()
        return torch.cat([q.detach().flatten() for q in net.parameters()])
    out = {}
    for mu in (0.25, 0.85):
        a = traj(lambda ps: make_optimizer("adam_moq_b1x", ps, lr=3e-3, mu=mu, beta1=0.9))
        b = traj(lambda ps: make_optimizer("adam_moq", ps, lr=3e-3, mu=mu))
        c = traj(lambda ps: make_optimizer("vyas_soap_moq_b1x", ps, lr=3e-3, mu=mu, beta1=0.95))
        d = traj(lambda ps: make_optimizer("vyas_soap_moq", ps, lr=3e-3, mu=mu))
        e = traj(lambda ps: make_optimizer("vyas_soap_moq_b1x", ps, lr=3e-3, mu=mu, beta1=0.8))
        out[f"adam_b1x_vs_adam_moq@{mu}"] = float((a - b).abs().max())
        out[f"soap_b1x_vs_soap_moq@{mu}"] = float((c - d).abs().max())
        out[f"soap_b1x_0.8_differs@{mu}"] = float((e - d).abs().max())
        assert out[f"adam_b1x_vs_adam_moq@{mu}"] == 0.0 and out[f"soap_b1x_vs_soap_moq@{mu}"] == 0.0, out
        assert out[f"soap_b1x_0.8_differs@{mu}"] > 0.0, out
    return out


if __name__ == "__main__":
    worker_main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4])


def selftest_gates(steps: int = 25) -> Dict[str, float]:
    """(1) gate 'all' reproduces CanonicalSOAP_MoQ_Grad bit-for-bit; (2) moq_gate matches an independent
    per-element reference for 'shrink' and 'flip'."""
    out = {}
    trajs = []
    for cls_kw in [("moq", {}), ("all", {"gate": "all"})]:
        torch.manual_seed(5)
        net = nn.Sequential(nn.Linear(2, 8), nn.Tanh(), nn.Linear(8, 1))
        X = torch.randn(64, 2)
        opt = (CanonicalSOAP_MoQ_Grad if cls_kw[0] == "moq" else CanonicalSOAP_MoQ_Gated)(
            net.parameters(), lr=3e-3, betas=(0.95, 0.95), precondition_frequency=10, mu=0.85, **cls_kw[1])
        for _ in range(steps):
            opt.zero_grad(); (torch.sin(net(X)) ** 2).mean().backward(); opt.step()
        trajs.append(torch.cat([q.detach().flatten() for q in net.parameters()]))
    out["all_vs_moq_maxabs"] = float((trajs[0] - trajs[1]).abs().max())
    assert out["all_vs_moq_maxabs"] == 0.0, out
    g = torch.randn(1000, dtype=torch.float64); pv = torch.randn(1000, dtype=torch.float64); mu = 0.85
    ref_s = torch.tensor([gi + mu * (gi - pi) if gi * (gi - pi) < 0 else gi for gi, pi in zip(g.tolist(), pv.tolist())], dtype=torch.float64)
    ref_f = torch.tensor([gi + mu * (gi - pi) if gi * pi < 0 else gi for gi, pi in zip(g.tolist(), pv.tolist())], dtype=torch.float64)
    out["shrink_err"] = float((moq_gate(g, pv, mu, "shrink") - ref_s).abs().max())
    out["flip_err"] = float((moq_gate(g, pv, mu, "flip") - ref_f).abs().max())
    assert out["shrink_err"] < 1e-12 and out["flip_err"] < 1e-12, out
    return out


def selftest_adam_moq(steps: int = 30) -> Dict[str, float]:
    """(1) AdamMoQ with mu = 0 is bit-identical to torch Adam; (2) its update equals Adam applied to an explicitly
    extrapolated gradient sequence."""
    def train(make, extrap_mu=None):
        torch.manual_seed(5)
        net = nn.Sequential(nn.Linear(2, 8), nn.Tanh(), nn.Linear(8, 1)); X = torch.randn(64, 2)
        opt = make(net.parameters()); prev = None
        for _ in range(steps):
            opt.zero_grad(); (torch.sin(net(X)) ** 2).mean().backward()
            if extrap_mu is not None:
                raw = [q.grad.clone() for q in net.parameters()]
                if prev is not None:
                    for q, r0, p0 in zip(net.parameters(), raw, prev):
                        q.grad.copy_((1.0 + extrap_mu) * r0 - extrap_mu * p0)
                prev = raw
            opt.step()
        return torch.cat([q.detach().flatten() for q in net.parameters()])
    a = train(lambda ps: AdamMoQ(ps, lr=3e-3, betas=(0.9, 0.999), mu=0.0))
    b = train(lambda ps: torch.optim.Adam(ps, lr=3e-3, betas=(0.9, 0.999)))
    c = train(lambda ps: AdamMoQ(ps, lr=3e-3, betas=(0.9, 0.999), mu=0.85))
    d = train(lambda ps: torch.optim.Adam(ps, lr=3e-3, betas=(0.9, 0.999)), extrap_mu=0.85)
    out = {"mu0_vs_adam": float((a - b).abs().max()), "moq_vs_explicit": float((c - d).abs().max())}
    assert out["mu0_vs_adam"] < 1e-6 and out["moq_vs_explicit"] < 1e-6, out
    return out



def selftest_stage47() -> Dict[str, float]:
    """(1) the exact Kovasznay solution has zero residual and zero BC loss on both domains (float64);
    (2) kovasznay01 geometry: collocation in [0,1]^2, every BC point on the boundary, eval grid on [0,1]^2;
    (3) wc: default == explicit 20.0 bit-for-bit, and pde_loss(wc) == residual + wc/20 * constraint(20) for wc in {1, 100};
    (4) FourierPINN: deterministic under the seed, B is a buffer (not trained), second derivatives work;
    (5) PaperSOAP diag_small: small matrices follow an independent literal diagonal reference, larger ones are unchanged."""
    cpu = torch.device("cpu"); out = {}

    class Exact(nn.Module):
        def forward(self, x):
            return kov_uvp(x)
    for pde in KOV_PDES:
        b = {k: v.double() for k, v in build_schedule(pde, 1, 20, cpu)[0].items()}
        res, con = pde_loss_terms(pde, Exact(), b)
        out[pde + "_exact_residual"], out[pde + "_exact_bc"] = float(res.detach()), float(con.detach())
        # BC targets are built in float32 by build_schedule, so the BC term is ~1e-13, not 0
        assert out[pde + "_exact_residual"] < 1e-20 and out[pde + "_exact_bc"] < 1e-10, out
    b = build_schedule("kovasznay01", 1, 20, cpu)[0]
    assert float(b["xy_colloc"].min()) >= 0.0 and float(b["xy_colloc"].max()) <= 1.0
    assert bool(((b["xy_bc"] == 0.0) | (b["xy_bc"] == 1.0)).any(dim=1).all())
    pts, ref = get_eval_data("kovasznay01", cpu, "", "")
    assert float(pts.min()) == 0.0 and float(pts.max()) == 1.0 and ref.shape == (128 * 128, 3)
    worst = 0.0
    for pde in PDES + ["kovasznay01"]:
        set_seed(1); m = PINNMLP(2, PDE_OUT_DIM[pde], 16, 2).double()
        bb = {k: v.double() for k, v in build_schedule(pde, 1, 20, cpu)[0].items()}
        assert torch.equal(pde_loss(pde, m, bb), pde_loss(pde, m, bb, 20.0))
        r20, c20 = pde_loss_terms(pde, m, bb)
        for w in (1.0, 100.0):
            tot = pde_loss(pde, m, bb, w); r, c = pde_loss_terms(pde, m, bb, w)
            worst = max(worst, float(abs(tot - (r + c)) / tot), float(abs(tot - (r20 + c20 * w / 20.0)) / tot))
    out["wc_rel_err"] = worst
    assert worst < 1e-12, out
    set_seed(3); f1 = FourierPINN(2, 3, 16, 2); set_seed(3); f2 = FourierPINN(2, 3, 16, 2)
    assert torch.equal(f1.B, f2.B) and all(torch.equal(a, c) for a, c in zip(f1.parameters(), f2.parameters()))
    assert "B" not in dict(f1.named_parameters()) and "B" in dict(f1.named_buffers())
    lf = pde_loss("poisson", f1, build_schedule("poisson", 1, 20, cpu)[0])
    assert torch.isfinite(lf)
    torch.manual_seed(0)
    W0 = torch.randn(3, 4, dtype=torch.float64); W20 = torch.randn(5, 6, dtype=torch.float64)
    X1 = torch.randn(4, 7, dtype=torch.float64); X2 = torch.randn(6, 7, dtype=torch.float64)
    lr, lam, b2, mu = 0.05, 0.3, 0.95, MU

    def train(params, ds):
        opt = PaperSOAP(params, lr=lr, damping=lam, precondition_frequency=5, mu=mu, diag_small=ds)
        for _ in range(17):
            for q in params:
                q.grad = None
            loss = sum((torch.tanh(q @ (X1 if q.shape[1] == 4 else X2)) ** 2).sum() for q in params)
            loss.backward(); opt.step()
        return [q.detach() for q in params]
    Wa, W2a = train([W0.clone().requires_grad_(True), W20.clone().requires_grad_(True)], 3)
    (W2b,) = train([W20.clone().requires_grad_(True)], 0)
    W, v, V, prev = W0.clone(), torch.zeros_like(W0), torch.zeros_like(W0), None
    for _ in range(17):
        Wg = W.clone().requires_grad_(True)
        (G,) = torch.autograd.grad((torch.tanh(Wg @ X1) ** 2).sum(), Wg)
        Gm = (1 + mu) * G - mu * prev if prev is not None else G.clone()
        prev = G.clone()
        v = b2 * v + (1 - b2) * Gm * Gm
        V = mu * V - lr * Gm / torch.sqrt(v + lam)
        W = W + V
    out["diag_small_small_dev"] = float((Wa - W).abs().max())
    out["diag_small_large_dev"] = float((W2a - W2b).abs().max())
    assert out["diag_small_small_dev"] < 1e-12 and out["diag_small_large_dev"] == 0.0, out
    return out



def selftest_stage47d(steps: int = 20) -> Dict[str, float]:
    """(1) vyas_soap_b1x with beta1 0.95 == vyas_soap bit-for-bit; (2) SOAP+MoQ with mu = 0 == SOAP bit-for-bit, and a
    switch to mu = 0.85 after step 10 equals SOAP fed the explicitly extrapolated gradient from step 11 on;
    (3) measure_R (600 power iterations) equals lr * top eigenvalue of the dense P^-1/2 H P^-1/2 / c*."""
    out = {}

    def traj(make, switch_at=None, explicit_from=None):
        torch.manual_seed(5)
        net = nn.Sequential(nn.Linear(2, 8), nn.Tanh(), nn.Linear(8, 1)); X = torch.randn(64, 2)
        opt = make(net.parameters()); prev = None
        for k in range(1, steps + 1):
            if switch_at is not None and k == switch_at + 1:
                opt.mu = 0.85
            opt.zero_grad(); (torch.sin(net(X)) ** 2).mean().backward()
            raw = [q.grad.clone() for q in net.parameters()]
            if explicit_from is not None and k >= explicit_from:
                for q, r0, p0 in zip(net.parameters(), raw, prev):
                    q.grad.copy_(1.85 * r0 - 0.85 * p0)
            prev = raw
            opt.step()
        return torch.cat([q.detach().flatten() for q in net.parameters()])
    kw = dict(lr=3e-3, precondition_frequency=10)
    a = traj(lambda ps: make_optimizer("vyas_soap_b1x", ps, lr=3e-3, beta1=0.95))
    b = traj(lambda ps: make_optimizer("vyas_soap", ps, lr=3e-3))
    out["b1x_vs_soap"] = float((a - b).abs().max())
    c = traj(lambda ps: CanonicalSOAP_MoQ_Grad(ps, betas=(0.95, 0.95), mu=0.0, **kw))
    out["moq_mu0_vs_soap"] = float((c - b).abs().max())
    d = traj(lambda ps: CanonicalSOAP_MoQ_Grad(ps, betas=(0.95, 0.95), mu=0.0, **kw), switch_at=10)
    e = traj(lambda ps: CanonicalSOAP(ps, betas=(0.95, 0.95), **kw), explicit_from=11)
    out["switch_vs_explicit"] = float((d - e).abs().max())
    assert out["b1x_vs_soap"] == 0.0 and out["moq_mu0_vs_soap"] == 0.0 and out["switch_vs_explicit"] < 1e-6, out
    torch.manual_seed(0)
    net = nn.Sequential(nn.Linear(2, 5), nn.Tanh(), nn.Linear(5, 5), nn.Tanh(), nn.Linear(5, 1)).double()
    b0 = {"xy_colloc": torch.rand(64, 2, dtype=torch.float64), "xy_bc": torch.rand(16, 2, dtype=torch.float64),
          "u_bc": torch.zeros(16, 1, dtype=torch.float64)}
    opt = make_optimizer("adam", net.parameters(), lr=1e-3)
    for _ in range(5):
        opt.zero_grad(); pde_loss("poisson", net, b0).backward(); opt.step()
    params = list(net.parameters()); n = sum(q.numel() for q in params)

    def unflat(x):
        o, i = [], 0
        for q in params:
            o.append(x[i:i + q.numel()].view_as(q)); i += q.numel()
        return o
    res, con = pde_loss_terms("poisson", net, b0)
    grads = torch.autograd.grad(res + con, params, create_graph=True)
    hvp = lambda vecs: [h.detach() for h in _grad0(grads, params, grad_outputs=vecs, retain_graph=True)]
    flat = lambda vs: torch.cat([v.reshape(-1) for v in vs])
    I = torch.eye(n, dtype=torch.float64)
    H = torch.stack([flat(hvp(unflat(e_))) for e_ in I]); Ph = make_precond_sqrt(opt, params)
    Pm = torch.stack([flat(Ph(unflat(e_))) for e_ in I]); S = Pm @ H @ Pm.T
    ev = torch.linalg.eigvalsh((S + S.T) / 2)
    got = measure_R("poisson", net, opt, b0, 78.0, iters=600, seed=1) * 78.0 / 1e-3
    out["measure_R_rel_err"] = abs(got - float(ev[-1])) / max(abs(float(ev[-1])), abs(float(ev[0])))
    assert out["measure_R_rel_err"] < 1e-6, out
    return out
