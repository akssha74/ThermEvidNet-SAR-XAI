"""Sentinel verification tests for ThermEvidNet data schema, physics invariance, and XAI faithfulness."""
import os

import torch
from datasets import verify_zero_overlap
from models import ThermEvidNet, CSTCStem


def run_all_tests():
    # 1. Dataset zero-overlap verification
    ov = verify_zero_overlap()
    print("[PASS] Zero-overlap split check:", ov)

    # 2. Exact affine sensor invariance of CSTCStem local SCR
    stem = CSTCStem().eval()
    torch.manual_seed(0)
    x = torch.rand(2, 1, 128, 160) * 0.5 + 0.1
    x_shifted = 1.75 * x + 0.22  # arbitrary positive gain & offset shift across thermal cameras
    with torch.no_grad():
        xn1, scr1 = stem.compute_local_scr(x)
        xn2, scr2 = stem.compute_local_scr(x_shifted)
    err_xn = float((xn1 - xn2).abs().max().item())
    err_scr = float((scr1 - scr2).abs().max().item())
    assert err_xn < 1e-4, f"x_norm affine error too high: {err_xn}"
    assert err_scr < 1e-4, f"SCR affine error too high: {err_scr}"
    print(f"[PASS] CSTC affine invariance: max_err(x_norm)={err_xn:.2e}, max_err(SCR)={err_scr:.2e}")

    # 3. Exact additive completeness of ThermEvidNet
    model = ThermEvidNet(pretrained=False).eval()
    inp = torch.rand(1, 1, 512, 640)
    with torch.no_grad():
        out = model(inp)
        recon = out["phi_hot"] + out["phi_shape"] + out["phi_ctx"] + out["phi_veto"] + out["bias"]
        comp_err = float((recon - out["logits"]).abs().max().item())
        assert comp_err < 1e-5, f"Additive completeness error: {comp_err}"
    print(f"[PASS] Exact additive completeness: max_err={comp_err:.2e}")

    # 4. Monotonicity of test-time operator veto intervention
    with torch.no_grad():
        out_lo = model(inp, intervention_alpha=(1.0, 1.0, 1.0, 0.0))
        out_hi = model(inp, intervention_alpha=(1.0, 1.0, 1.0, 2.0))
        diff = out_hi["logits"] - out_lo["logits"]
        assert float(diff.max().item()) <= 1e-6, "Increasing alpha_veto must monotonically decrease logits!"
    print(f"[PASS] Operator veto monotonicity: max(z_hi - z_lo)={float(diff.max().item()):.2e}, mean={float(diff.mean().item()):.4f}")

    # 5. Parameter counts of all model families
    from models import CenterDetBB, BlackBoxAttnDet, MonoProtoDet
    for name, cls in [("ThermEvidNet", ThermEvidNet), ("CenterDetBB", CenterDetBB), ("BlackBoxAttnDet", BlackBoxAttnDet), ("MonoProtoDet", MonoProtoDet)]:
        m = cls(pretrained=False)
        print(f"  Model {name:16s}: {sum(p.numel() for p in m.parameters())/1e6:.3f}M params")


if __name__ == "__main__":
    run_all_tests()
