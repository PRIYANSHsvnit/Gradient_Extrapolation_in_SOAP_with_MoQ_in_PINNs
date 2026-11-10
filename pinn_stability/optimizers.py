"""Public optimizer API, backed by the frozen Stage 46 implementation.

Keeping the numerical implementation intact avoids quietly changing the method
that produced the published evidence. Earlier-stage training uses archive.core.
"""
from .archive import core

CanonicalSOAP = core().CanonicalSOAP
PaperSOAP = core().PaperSOAP
AdamMoQ = core().AdamMoQ
CanonicalSOAP_MoQ_Grad = core().CanonicalSOAP_MoQ_Grad
CanonicalSOAP_MoQ_Gated = core().CanonicalSOAP_MoQ_Gated
make_optimizer = core().make_optimizer
