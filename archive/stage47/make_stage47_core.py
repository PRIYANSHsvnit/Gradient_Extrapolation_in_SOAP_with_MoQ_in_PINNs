"""Builds stage47/stage47_core.py = stage46/stage46_core.py + (registered in STAGE47_PROTOCOL.md):
  (i)   PDE "kovasznay01": Kovasznay flow on the source study's domain [0,1]^2 (joint (u,v,p) metric is returned as before)
  (ii)  run-level constraint weight wc (default 20.0 -> bit-identical to Stage 46)
  (iii) run-level architecture: "mlp" (default) or "ff" (fixed Fourier-feature embedding + the same tanh MLP)
  (iv)  PaperSOAP option diag_small (diagonal preconditioner for matrices with min side <= diag_small; default 0 = off)
        and run-level paper_kw (beta2 / precondition_frequency / diag_small) for the reconstruction-variant sweep
Usage: python make_stage47_core.py"""
from pathlib import Path

HERE = Path(__file__).resolve().parent
s = (HERE.parent / "stage46" / "stage46_core.py").read_text(encoding="utf-8")


def rep(a, b, count=1):
    global s
    assert s.count(a) == count, (s.count(a), a[:90])
    s = s.replace(a, b)


def block_rep(start, end, pairs):
    """Replace inside the text block [start, end) only; pairs = [(old, new, expected_count)]."""
    global s
    i = s.index(start); j = s.index(end, i + len(start))
    blk = s[i:j]
    for a, b, n in pairs:
        assert blk.count(a) == n, (start[:40], a, blk.count(a), n)
        blk = blk.replace(a, b)
    s = s[:i] + blk + s[j:]


rep('"""Stage 46 core = Stage 45 core', '''"""Stage 47 core = Stage 46 core + review-gap options (all defaults reproduce Stage 46 bit-for-bit):
  pde "kovasznay01"   : Kovasznay flow (Re 40) on the source study's domain [0,1]^2
  run-level "wc"      : constraint weight in the loss (default 20.0)
  run-level "arch"    : "mlp" (default) | "ff" = fixed Fourier features [cos 2piBx, sin 2piBx], B ~ N(0,1) 2x64, + tanh MLP
  run-level "paper_kw": PaperSOAP overrides {beta2, precondition_frequency, diag_small} (reconstruction variants)
--- Stage 46 docstring ---
Stage 46 core = Stage 45 core''')

# ---------------------------------------------------------------- (iii) Fourier-feature network
rep('''def set_seed(seed: int):''', '''class FourierPINN(nn.Module):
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


def set_seed(seed: int):''')

# ---------------------------------------------------------------- (iv) PaperSOAP diag_small + paper_kw
rep('''                 mu=MU, extrapolate=True, velocity=True):
        defaults = dict(lr=lr, beta2=beta2, damping=damping, F=precondition_frequency,
                        mu=mu, extrapolate=extrapolate, velocity=velocity)''',
    '''                 mu=MU, extrapolate=True, velocity=True, diag_small: int = 0):
        defaults = dict(lr=lr, beta2=beta2, damping=damping, F=precondition_frequency,
                        mu=mu, extrapolate=extrapolate, velocity=velocity, diag_small=int(diag_small))''')
rep('''            lr, b2, lam, F, mu = g["lr"], g["beta2"], g["damping"], g["F"], g["mu"]''',
    '''            lr, b2, lam, F, mu = g["lr"], g["beta2"], g["damping"], g["F"], g["mu"]
            ds = g["diag_small"]  # matrices with min(shape) <= ds use the diagonal fallback (0 = never)''')
rep('''                    if p.dim() >= 2:
                        st["A"] = ''', '''                    if p.dim() >= 2 and min(p.shape) > ds:
                        st["A"] = ''')
rep('''                if p.dim() >= 2:
                    st["A"].mul_''', '''                if p.dim() >= 2 and min(p.shape) > ds:
                    st["A"].mul_''')
rep('''        lam = opt.param_groups[0]["damping"]
        for p in params:
            st = opt.state[p]
            if p.dim() >= 2:''', '''        lam = opt.param_groups[0]["damping"]
        ds = opt.param_groups[0].get("diag_small", 0)
        for p in params:
            st = opt.state[p]
            if p.dim() >= 2 and min(p.shape) > ds:''')
rep('''def make_optimizer(arm: str, params, damping: Optional[float] = None,
                   lr: Optional[float] = None, mu: Optional[float] = None):''',
    '''def make_optimizer(arm: str, params, damping: Optional[float] = None,
                   lr: Optional[float] = None, mu: Optional[float] = None, paper_kw: Optional[dict] = None):''')
rep('''    mu = MU if mu is None else mu
    if arm == "adam":''', '''    mu = MU if mu is None else mu
    if paper_kw and arm not in PAPER_ARMS:
        raise ValueError("paper_kw only applies to the paper arms")
    if arm == "adam":''')
rep('''        return PaperSOAP(params, lr=default_lr if lr is None else lr, damping=damping, mu=mu, **kw)''',
    '''        kw.update(paper_kw or {})
        return PaperSOAP(params, lr=default_lr if lr is None else lr, damping=damping, mu=mu, **kw)''')

# ---------------------------------------------------------------- (i) kovasznay01
rep('''PDE_OUT_DIM = {"poisson": 1, "burgers": 1, "kovasznay": 3, "allen_cahn": 1, "helmholtz": 1}''',
    '''PDE_OUT_DIM = {"poisson": 1, "burgers": 1, "kovasznay": 3, "allen_cahn": 1, "helmholtz": 1, "kovasznay01": 3}
KOV_PDES = ("kovasznay", "kovasznay01")  # same equations; kovasznay01 = the source study's domain [0,1]^2''')
rep('''    if pde in ("poisson", "helmholtz", "kovasznay"):''', '''    if pde in ("poisson", "helmholtz", "kovasznay", "kovasznay01"):''')
rep('''"kovasznay": (-0.5, 1.0, -0.5, 1.5)}[pde]''', '''"kovasznay": (-0.5, 1.0, -0.5, 1.5),
                                  "kovasznay01": (0.0, 1.0, 0.0, 1.0)}[pde]''')
rep('''"helmholtz": helmholtz_exact, "kovasznay": kov_uvp}[pde](pts)''',
    '''"helmholtz": helmholtz_exact, "kovasznay": kov_uvp, "kovasznay01": kov_uvp}[pde](pts)''')
rep('''        if pde == "kovasznay":
            vel = ''', '''        if pde in KOV_PDES:
            vel = ''')
rep('''            elif pde == "allen_cahn":
                xc = torch.rand(n_pde, 1, device=dev) * 2 - 1''', '''            elif pde == "kovasznay01":
                xc = torch.rand(n_pde, 1, device=dev)
                yc = torch.rand(n_pde, 1, device=dev)
                sx = torch.rand(n_bc // 4, 1, device=dev)
                sy = torch.rand(n_bc // 4, 1, device=dev)
                bc = torch.cat([torch.cat([sx, torch.ones_like(sx)], 1), torch.cat([sx, torch.zeros_like(sx)], 1),
                                torch.cat([torch.ones_like(sy), sy], 1), torch.cat([torch.zeros_like(sy), sy], 1)], 0)
                cur = {"xy_colloc": torch.cat([xc, yc], 1), "xy_bc": bc, "uvp_bc": kov_uvp(bc)}
            elif pde == "allen_cahn":
                xc = torch.rand(n_pde, 1, device=dev) * 2 - 1''')

# ---------------------------------------------------------------- (ii) constraint weight wc
block_rep("def pde_loss(pde: str, model, b) -> torch.Tensor:", "\n\n\n# ====", [
    ("def pde_loss(pde: str, model, b) -> torch.Tensor:", "def pde_loss(pde: str, model, b, wc: float = 20.0) -> torch.Tensor:", 1),
    ("20.0 * ", "wc * ", 6),
    ('    if pde == "kovasznay":', "    if pde in KOV_PDES:", 1)])
block_rep("def loss_components(", "def error_by_time(", [('    if pde == "kovasznay":', "    if pde in KOV_PDES:", 1)])
block_rep("def pde_loss_terms(pde: str, model, b):", "def _grad0(", [
    ("def pde_loss_terms(pde: str, model, b):", "def pde_loss_terms(pde: str, model, b, wc: float = 20.0):", 1),
    ("20.0 * ", "wc * ", 6),
    ("constraint already weighted (x20)", "constraint already weighted (x wc, default 20)", 1),
    ('    if pde == "kovasznay":', "    if pde in KOV_PDES:", 1)])
rep('''def curvature_diagnostics(pde, model, opt, batch, iters=15, seed=0) -> Dict[str, float]:''',
    '''def curvature_diagnostics(pde, model, opt, batch, iters=15, seed=0, wc: float = 20.0) -> Dict[str, float]:''')
rep('''    res, con = pde_loss_terms(pde, model, batch)
    g_res''', '''    res, con = pde_loss_terms(pde, model, batch, wc)
    g_res''')

# ---------------------------------------------------------------- run_one / worker plumbing
rep('''            diag_iters: int = 15, width: int = 128) -> Dict[str, Any]:''',
    '''            diag_iters: int = 15, width: int = 128, wc: float = 20.0, arch: str = "mlp",
            paper_kw: Optional[dict] = None) -> Dict[str, Any]:''')
rep('''    model = PINNMLP(2, PDE_OUT_DIM[pde], int(width), 4).to(dev)''',
    '''    model = make_model(arch, PDE_OUT_DIM[pde], width).to(dev)''')
rep('''    opt = make_optimizer(arm, model.parameters(), damping, lr=lr, mu=mu)''',
    '''    opt = make_optimizer(arm, model.parameters(), damping, lr=lr, mu=mu, paper_kw=paper_kw)''')
rep('''        loss = pde_loss(pde, model, sched[st - 1])''', '''        loss = pde_loss(pde, model, sched[st - 1], wc)''')
rep('''iters=diag_iters, seed=seed * 100003 + st)''', '''iters=diag_iters, seed=seed * 100003 + st, wc=wc)''')
rep('''        "curvature": diag, "diag_secs": round(diag_secs, 2), "n_params": n_params,''',
    '''        "curvature": diag, "diag_secs": round(diag_secs, 2), "n_params": n_params,
        "wc": wc, "arch": arch, "paper_kw": paper_kw,''')
rep('''                          diag_iters=r.get("diag_iters", 15), width=r.get("width", 128))''',
    '''                          diag_iters=r.get("diag_iters", 15), width=r.get("width", 128),
                          wc=r.get("wc", 20.0), arch=r.get("arch", "mlp"), paper_kw=r.get("paper_kw"))''')
rep('''        res["width"] = r.get("width", 128)''', '''        res["width"] = r.get("width", 128)
        for f in ("wc", "arch", "paper_kw", "variant"):
            res[f] = r.get(f, {"wc": 20.0, "arch": "mlp"}.get(f))''')

# ---------------------------------------------------------------- 47D: beta1-matched SOAP, mid-run switches, R-controlled lr
rep('''                   lr: Optional[float] = None, mu: Optional[float] = None, paper_kw: Optional[dict] = None):''',
    '''                   lr: Optional[float] = None, mu: Optional[float] = None, paper_kw: Optional[dict] = None,
                   beta1: Optional[float] = None):''')
rep('''    if arm == "vyas_soap_b90":''', '''    if arm == "vyas_soap_b1x":   # 47D: SOAP with a run-level beta1 (stability-limit-matched control)
        assert beta1 is not None, "vyas_soap_b1x needs beta1"
        return CanonicalSOAP(params, lr=LR if lr is None else lr, betas=(float(beta1), 0.95), precondition_frequency=10)
    if arm == "vyas_soap_b90":''')
rep('''            paper_kw: Optional[dict] = None) -> Dict[str, Any]:''',
    '''            paper_kw: Optional[dict] = None, beta1: Optional[float] = None, switch: Optional[dict] = None,
            adaptive: Optional[dict] = None) -> Dict[str, Any]:''')
rep('''    opt = make_optimizer(arm, model.parameters(), damping, lr=lr, mu=mu, paper_kw=paper_kw)''',
    '''    opt = make_optimizer(arm, model.parameters(), damping, lr=lr, mu=mu, paper_kw=paper_kw, beta1=beta1)
    ad_trace, ad_frozen, ad_freeze_step, ctrl_secs = [], False, None, 0.0''')
rep('''    for st in range(1, steps + 1):
        opt.zero_grad(set_to_none=False)''', '''    for st in range(1, steps + 1):
        if switch is not None and st == int(switch["at"]) + 1:   # 47D: change mu and/or lr after step "at"
            if "mu" in switch:
                assert hasattr(opt, "mu"), "mu switch needs an extrapolating optimizer"
                opt.mu = float(switch["mu"]); mu_tel = float(switch["mu"])
            if "lr_factor" in switch:
                for grp in opt.param_groups:
                    grp["lr"] = grp["lr"] * float(switch["lr_factor"])
        opt.zero_grad(set_to_none=False)''')
rep('''            d["lr_used"] = opt.param_groups[0]["lr"]
            diag.append(d)
            diag_secs += time.time() - t_d''', '''            d["lr_used"] = opt.param_groups[0]["lr"]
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
            ctrl_secs += time.time() - t_c''')
rep('''        "wc": wc, "arch": arch, "paper_kw": paper_kw,''', '''        "wc": wc, "arch": arch, "paper_kw": paper_kw, "beta1": beta1, "switch": switch, "adaptive": adaptive,
        "adaptive_trace": ad_trace, "adaptive_freeze_step": ad_freeze_step, "ctrl_secs": round(ctrl_secs, 2),
        "lr_final": opt.param_groups[0]["lr"],''')
rep('''                          wc=r.get("wc", 20.0), arch=r.get("arch", "mlp"), paper_kw=r.get("paper_kw"))''',
    '''                          wc=r.get("wc", 20.0), arch=r.get("arch", "mlp"), paper_kw=r.get("paper_kw"),
                          beta1=r.get("beta1"), switch=r.get("switch"), adaptive=r.get("adaptive"))''')
rep('''        for f in ("wc", "arch", "paper_kw", "variant"):''', '''        for f in ("wc", "arch", "paper_kw", "variant", "beta1", "switch", "adaptive"):''')
rep('''def selftest_precond(''', '''def measure_R(pde, model, opt, batch, cstar: float, iters: int = 15, seed: int = 0, wc: float = 20.0) -> float:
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


def selftest_precond(''')
s = s.replace("stage46_core.py <runlist.json>", "stage47_core.py <runlist.json>")

s += '''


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
'''
s += '''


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
'''
(HERE / "stage47_core.py").write_text(s, encoding="utf-8")
print("wrote stage47_core.py")
