"""Builds stage48/stage48_core.py = stage47/stage47_core.py + (registered in STAGE48_PROTOCOL.md):
  adam_moq_b1x       : torch Adam fed the MoQ gradient, betas (beta1, 0.999)   (c* = 2(1+b1)/((1-b1)(1+2mu)))
  vyas_soap_moq_b1x  : Vyas SOAP fed the MoQ gradient, betas (beta1, 0.95)     (same c*)
  selftest_stage48() : both new arms reproduce adam_moq / vyas_soap_moq bit-for-bit at their default beta1
Nothing else changes, so every Stage 44-47 configuration trains bit-identically.
Usage: python make_stage48_core.py"""
from pathlib import Path

HERE = Path(__file__).resolve().parent
s = (HERE.parent / "stage47" / "stage47_core.py").read_text(encoding="utf-8")


def rep(a, b, count=1):
    global s
    assert s.count(a) == count, (s.count(a), a[:90])
    s = s.replace(a, b)


rep('"""Stage 47 core = Stage 46 core', '''"""Stage 48 core = Stage 47 core + run-level beta1 for the extrapolating arms (new settings of the stability law):
  adam_moq_b1x       : torch Adam fed the MoQ gradient, betas (beta1, 0.999)
  vyas_soap_moq_b1x  : Vyas SOAP fed the MoQ gradient, betas (beta1, 0.95)
  All other arms are unchanged (bit-identical to Stage 47).
--- Stage 47 docstring ---
Stage 47 core = Stage 46 core''')

rep('''    if arm == "vyas_soap_b90":
        return CanonicalSOAP(''', '''    if arm == "adam_moq_b1x":    # 48C: Adam+MoQ with a run-level beta1 (new law settings)
        assert beta1 is not None, "adam_moq_b1x needs beta1"
        return AdamMoQ(params, lr=LR if lr is None else lr, betas=(float(beta1), 0.999), mu=mu)
    if arm == "vyas_soap_moq_b1x":   # 48C: SOAP+MoQ with a run-level beta1 (new law settings)
        assert beta1 is not None, "vyas_soap_moq_b1x needs beta1"
        return CanonicalSOAP_MoQ_Grad(params, lr=LR if lr is None else lr, betas=(float(beta1), 0.95),
                                      precondition_frequency=10, mu=mu)
    if arm == "vyas_soap_b90":
        return CanonicalSOAP(''')

rep('''if __name__ == "__main__":
    worker_main(''', '''def selftest_stage48(steps: int = 25) -> Dict[str, float]:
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
    worker_main(''')

(HERE / "stage48_core.py").write_text(s, encoding="utf-8")
print("wrote", HERE / "stage48_core.py")
