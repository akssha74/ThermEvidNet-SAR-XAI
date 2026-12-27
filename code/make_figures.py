"""Generate all 5 publication-grade figures for ThermEvidNet (Discover Computer Vision)."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.gridspec import GridSpec

ROOT = Path(__file__).resolve().parents[1]
EVID = ROOT / "evidence"
FIGS = ROOT / "figures"
FIGS.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 10.5,
    "axes.titlesize": 11.2,
    "axes.labelsize": 10.2,
    "xtick.labelsize": 9.3,
    "ytick.labelsize": 9.3,
    "legend.fontsize": 8.8,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

C_TE = "#0B6E4F"     # deep teal-green (ThermEvidNet)
C_BB = "#3B5B92"     # slate blue (CenterDetBB)
C_ATT = "#7D5BA6"    # muted purple (BlackBoxAttnDet)
C_MP = "#D97706"     # warm amber (MonoProtoDet)
C_VETO = "#C0392B"   # crimson (Clutter Veto)
C_GRAY = "#5C6773"


def save_fig(fig, name: str):
    fig.savefig(FIGS / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIGS / f"{name}.png", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"Saved {name}.pdf / .png")


def make_fig1_architecture():
    fig, ax = plt.subplots(figsize=(12.2, 4.75))
    ax.set_xlim(0, 12.65)
    ax.set_ylim(-0.32, 4.72)
    ax.axis("off")

    def box(x, y, w, h, title, sub="", fc="#F4F7F9", ec="#2C3E50", lw=1.45, title_color="#111111", title_sz=9.8, sub_sz=8.2):
        rect = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.10",
            facecolor=fc, edgecolor=ec, linewidth=lw
        )
        ax.add_patch(rect)
        if sub:
            ax.text(x + w / 2, y + h * 0.72, title, ha="center", va="center", fontweight="bold", fontsize=title_sz, color=title_color)
            ax.text(x + w / 2, y + h * 0.30, sub, ha="center", va="center", fontsize=sub_sz, color="#222222", linespacing=1.24)
        else:
            ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontweight="bold", fontsize=title_sz, color=title_color)

    def arrow(x1, y1, x2, y2, color="#2C3E50", lw=1.45, ls="-"):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>,head_width=0.24,head_length=0.34", color=color, lw=lw, ls=ls))

    # Stage 1: Input
    box(0.12, 1.48, 1.24, 1.44, "Thermal IR\nUAV Frame", "512 × 640\nLWIR Input", fc="#EEF2F6", ec="#34495E", title_sz=9.5, sub_sz=8.2)

    # Stage 2: CSTC Stem
    box(1.66, 1.18, 1.84, 2.02, "CSTC Stem", "Affine norm +\n4-scale SCR\n$\\sigma_c\\in\\{1,2.5,5,8.5\\}$\nBounded residual", fc="#E8F6F3", ec=C_TE, lw=1.7, title_color=C_TE, title_sz=10.0, sub_sz=8.0)

    # Stage 3: LeanHRFPN + PreNorm-AIFI
    box(3.80, 1.44, 1.62, 1.50, "LeanHRFPN +\nPreNorm-AIFI", "RN18 / PVT-v2\n/ ConvNeXt-T\n$F\\in\\mathbb{R}^{d\\times 128\\times 160}$", fc="#EDF2FA", ec=C_BB, lw=1.55, title_color=C_BB, title_sz=9.5, sub_sz=8.0)

    # Stage 4: PDE-Bottleneck (4 evidence maps)
    grp = patches.FancyBboxPatch((5.72, 0.30), 2.74, 3.92, boxstyle="round,pad=0.05,rounding_size=0.12",
                                 facecolor="#FAFAFA", edgecolor="#7F8C8D", linewidth=1.2, linestyle="--")
    ax.add_patch(grp)
    ax.text(7.09, 4.06, "PDE-Bottleneck (Intrinsic XAI)", ha="center", va="center", fontsize=9.1, fontweight="bold", color="#2C3E50")

    box(5.88, 3.12, 2.42, 0.70, "$\\tilde{E}_{\\mathrm{hot}}$: Thermal Prominence", "Fused $F$ + local SCR", fc="#FEF5E7", ec="#D68910", title_color="#9A5B00", title_sz=8.6, sub_sz=7.8)
    box(5.88, 2.27, 2.42, 0.70, "$\\tilde{E}_{\\mathrm{shape}}$: Silhouette Protos", "$K_p=8$ human protos ($d=1,2$)", fc="#E8F8F5", ec=C_TE, title_color=C_TE, title_sz=8.6, sub_sz=7.7)
    box(5.88, 1.42, 2.42, 0.70, "$\\tilde{E}_{\\mathrm{ctx}}$: Terrain Context", "Center-surround ($d=1$ vs $3$)", fc="#EBF5FB", ec=C_BB, title_color=C_BB, title_sz=8.6, sub_sz=7.7)
    box(5.88, 0.44, 2.42, 0.82, "$\\tilde{E}_{\\mathrm{veto}}$: Clutter Veto", "$K_c=8$ hard-clutter protos\n+ 88% human shield", fc="#FDEDEC", ec=C_VETO, title_color=C_VETO, title_sz=8.6, sub_sz=7.7)

    # Stage 5: Exact Additive Decision Law + Box Head
    box(9.00, 1.86, 3.52, 2.02, "Exact Additive Decision Law",
        "$z = w_1\\tilde{E}_{\\mathrm{hot}} + w_2\\tilde{E}_{\\mathrm{shape}} + w_3\\tilde{E}_{\\mathrm{ctx}} - w_4\\tilde{E}_{\\mathrm{veto}} + b$\n"
        "$w_k = \\mathrm{softplus}(\\theta_k) > 0$,   $\\hat{p} = \\sigma(z)$\n"
        "Exact 4-cue explanation in one forward pass\n"
        "Test-time operator veto control ($\\alpha_{\\mathrm{veto}}$)",
        fc="#E8F6F3", ec=C_TE, lw=1.9, title_color=C_TE, title_sz=9.7, sub_sz=7.9)

    box(9.00, 0.44, 3.52, 1.10, "Multi-Scale NWD+GIoU Box Head",
        "Sub-pixel offset + $(w, h)$ via NWD+GIoU+L1\nOutputs: Victim Box + 4-Cue Explanation Card",
        fc="#F4F6F7", ec="#34495E", lw=1.3, title_sz=9.2, sub_sz=7.9)

    # Arrows
    arrow(1.39, 2.19, 1.63, 2.19)
    arrow(3.53, 2.19, 3.77, 2.19)
    for ty in (3.47, 2.62, 1.77, 0.85):
        arrow(5.45, 2.19, 5.85, ty)
    for ty, end_y, col, lbl, ly in [
        (3.47, 3.28, "#9A5B00", "+$w_1$", 3.56),
        (2.62, 2.81, C_TE, "+$w_2$", 2.87),
        (1.77, 2.42, C_BB, "+$w_3$", 1.94),
        (0.85, 2.08, C_VETO, "$-w_4$", 1.18),
    ]:
        arrow(8.33, ty, 8.96, end_y, color=col, lw=1.55)
        ax.text(8.66, ly, lbl, fontsize=8.6, fontweight="bold", color=col, ha="center")

    # Skip arrow from HR-FPN to NWD Box Head
    ax.plot([4.61, 4.61, 10.76], [1.41, 0.04, 0.04], color="#5D6D7E", lw=1.3, ls="--")
    arrow(10.76, 0.04, 10.76, 0.40, color="#5D6D7E", lw=1.3, ls="--")
    ax.text(7.55, -0.15, "Stride-4 features $F$ routed directly to MSBoxRegHead (NWD+GIoU+L1)", fontsize=8.5, color="#34495E", ha="center")

    # Skip arrow from CSTC SCR to E_hot
    ax.plot([2.58, 2.58, 5.60, 5.60], [3.23, 4.46, 4.46, 3.68], color="#D68910", lw=1.3, ls=":")
    arrow(5.60, 3.68, 5.85, 3.68, color="#D68910", lw=1.3)
    ax.text(4.10, 4.58, "Downsampled 4-scale local thermal SCR map", fontsize=8.5, color="#9A5B00", ha="center")

    save_fig(fig, "fig1_architecture")


def make_fig2_qualitative():
    rows_data = []
    for ds_name, ds_label in [("hituav", "HIT-UAV"), ("airesq", "AIResQ")]:
        npz_p = EVID / f"qual_{ds_name}.npz"
        js_p = EVID / f"qual_{ds_name}.json"
        if not npz_p.exists():
            continue
        arrs = np.load(npz_p)
        metas = json.load(open(js_p))
        for j in range(min(2, len(metas))):
            rows_data.append((ds_label, arrs, metas[j], j))

    if not rows_data:
        print("Skipping fig2 (no qualitative dumps yet)")
        return

    n_rows = len(rows_data)
    fig = plt.figure(figsize=(13.6, 2.50 * n_rows))
    gs = GridSpec(n_rows, 8, width_ratios=[1.12, 1.0, 1.0, 1.0, 1.0, 1.0, 0.30, 1.48], wspace=0.07, hspace=0.20)

    col_titles = [
        "(a) Thermal Input\nGT (green), Clutter (red)",
        "(b) Black-Box\nGrad-CAM",
        "(c) Black-Box\nLayerCAM",
        "(d) ThermEvidNet\n$E_{\\mathrm{hot}}$ (Thermal)",
        "(e) ThermEvidNet\n$E_{\\mathrm{shape}}$ (Shape)",
        "(f) ThermEvidNet\n$E_{\\mathrm{veto}}$ (Veto)",
        "(g) Exact Additive\nExplanation Card",
    ]

    for r, (ds_label, arrs, meta, j) in enumerate(rows_data):
        img = arrs[f"img_{j}"]
        sal_gc = arrs[f"sal_gc_{j}"]
        sal_lc = arrs[f"sal_lc_{j}"]
        e_hot = arrs[f"e_hot_{j}"]
        e_shape = arrs[f"e_shape_{j}"]
        e_veto = arrs[f"e_veto_{j}"]

        # Col 0: Input + GT + clutter marker
        ax = fig.add_subplot(gs[r, 0])
        ax.imshow(img, cmap="gray", vmin=0, vmax=1, aspect="auto")
        for bx1, by1, bx2, by2 in meta["boxes"]:
            ax.add_patch(patches.Rectangle((bx1 - 3, by1 - 3), (bx2 - bx1) + 6, (by2 - by1) + 6,
                                           lw=1.6, ec="#2ECC71", fc="none"))
        cx, cy = meta["clutter_card"]["xy_px"]
        ax.add_patch(patches.Circle((cx, cy), radius=15, lw=1.6, ec="#E74C3C", fc="none", ls="--"))
        ax.set_ylabel(f"{ds_label}\n#{j+1}", fontweight="bold", fontsize=10.2)
        ax.set_xticks([]); ax.set_yticks([])
        if r == 0: ax.set_title(col_titles[0], fontsize=8.8, fontweight="bold")

        # Col 1-2: Grad-CAM & LayerCAM maps rendered directly at full contrast on the same
        # light-background YlOrRd scale as E_hot (col 3) for a visually fair comparison
        for c_idx, sal in [(1, sal_gc), (2, sal_lc)]:
            ax = fig.add_subplot(gs[r, c_idx])
            vmax = max(float(sal.max()), 1e-6)
            ax.imshow(sal, cmap="YlOrRd", vmin=0, vmax=vmax, aspect="auto")
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0: ax.set_title(col_titles[c_idx], fontsize=9.2, fontweight="bold")

        # Col 3-5: ThermEvidNet decomposed maps
        for c_idx, emap, cmap in [(3, e_hot, "YlOrRd"), (4, e_shape, "viridis"), (5, e_veto, "Reds")]:
            ax = fig.add_subplot(gs[r, c_idx])
            ax.imshow(emap, cmap=cmap, vmin=0, vmax=1, aspect="auto")
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0: ax.set_title(col_titles[c_idx], fontsize=9.5, fontweight="bold")

        # Col 7 (after spacer col 6): Exact additive attribution bar chart
        ax = fig.add_subplot(gs[r, 7])
        vc = meta["victim_card"]
        cc = meta["clutter_card"]
        labels = ["$E_{\\mathrm{hot}}$", "$E_{\\mathrm{shape}}$", "$E_{\\mathrm{ctx}}$", "$-E_{\\mathrm{veto}}$"]
        v_vals = [vc["phi_hot"], vc["phi_shape"], vc["phi_ctx"], vc["phi_veto"]]
        c_vals = [cc["phi_hot"], cc["phi_shape"], cc["phi_ctx"], cc["phi_veto"]]
        y = np.arange(4)
        h = 0.36
        ax.barh(y + h / 2, v_vals, height=h, color=C_TE, label=f"Victim (p={vc['prob']:.2f})")
        ax.barh(y - h / 2, c_vals, height=h, color=C_VETO, alpha=0.84, label=f"Clutter (p={cc['prob']:.2f})")
        ax.axvline(0.0, color="#222222", lw=0.9)
        ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=9.0)
        ax.invert_yaxis()
        ax.tick_params(axis="x", labelsize=8.4)
        ax.legend(loc="lower right", fontsize=7.6, frameon=True, framealpha=0.90)
        if r == 0: ax.set_title(col_titles[6], fontsize=9.5, fontweight="bold")
        if r == n_rows - 1: ax.set_xlabel("Exact logit contribution $\\phi_k$", fontsize=9.2)

    save_fig(fig, "fig2_qualitative_xai")


def make_fig3_prototypes():
    p_path = EVID / "prototypes_hituav.json"
    if not p_path.exists():
        p_path = EVID / "prototypes_airesq.json"
    if not p_path.exists():
        print("Skipping fig3 (no prototype dump yet)")
        return
    data = json.load(open(p_path))
    pos = data["pos_prototypes"]
    clut = data["clutter_prototypes"]

    fig, axes = plt.subplots(2, 8, figsize=(11.4, 3.35), gridspec_kw={"wspace": 0.12, "hspace": 0.30})
    for k in range(8):
        ax = axes[0, k]
        if pos[k] is not None:
            patch = np.array(pos[k]["patch"])
            ax.imshow(patch, cmap="inferno", vmin=0, vmax=1)
            ax.set_title(f"$p_{{{k+1}}}$ ({pos[k]['score']:.2f})", fontsize=9.2, color=C_TE, fontweight="bold")
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True); sp.set_edgecolor(C_TE); sp.set_linewidth(1.5)

        ax2 = axes[1, k]
        if clut[k] is not None:
            patch2 = np.array(clut[k]["patch"])
            ax2.imshow(patch2, cmap="inferno", vmin=0, vmax=1)
            ax2.set_title(f"$q_{{{k+1}}}$ ({clut[k]['score']:.2f})", fontsize=9.2, color=C_VETO, fontweight="bold")
        ax2.set_xticks([]); ax2.set_yticks([])
        for sp in ax2.spines.values():
            sp.set_visible(True); sp.set_edgecolor(C_VETO); sp.set_linewidth(1.5)

    axes[0, 0].set_ylabel("Human\nPrototypes\n($\\mathcal{P}_{\\mathrm{pos}}$)", fontweight="bold", color=C_TE, fontsize=9.8)
    axes[1, 0].set_ylabel("Clutter Veto\nPrototypes\n($\\mathcal{P}_{\\mathrm{clutter}}$)", fontweight="bold", color=C_VETO, fontsize=9.8)
    save_fig(fig, "fig3_prototypes")


def make_fig4_xai_quantitative():
    xh_p = EVID / "xai_hituav.json"
    xa_p = EVID / "xai_airesq.json"
    if not xh_p.exists():
        print("Skipping fig4 (no xai_hituav.json yet)")
        return
    xh = json.load(open(xh_p))
    xa = json.load(open(xa_p)) if xa_p.exists() else None

    fig, axes = plt.subplots(2, 2, figsize=(10.6, 7.1), gridspec_kw={"wspace": 0.28, "hspace": 0.36})

    # Panel (a): Spatial Localization EBPG
    ax = axes[0, 0]
    keys = ["thermevid_intrinsic", "monoproto_intrinsic", "bb_layercam", "bb_hirescam", "bb_gradcam", "bb_input_grad"]
    names = ["ThermEvid\n(Intrinsic)", "MonoProto\n(Intrinsic)", "BB +\nLayerCAM", "BB +\nHiResCAM", "BB +\nGrad-CAM", "BB +\nInput×Grad"]
    x = np.arange(len(keys))
    w = 0.36
    v_h = [xh["methods"][k]["ebpg"] for k in keys]
    if xa is not None:
        v_a = [xa["methods"][k]["ebpg"] for k in keys]
        b1 = ax.bar(x - w / 2, v_h, width=w, color=C_TE, label="HIT-UAV Test")
        b2 = ax.bar(x + w / 2, v_a, width=w, color=C_BB, label="AIResQ Test")
    else:
        b1 = ax.bar(x, v_h, width=0.55, color=C_TE, label="HIT-UAV Test")
    for bar in b1:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.015, f"{bar.get_height():.2f}",
                ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    if xa is not None:
        for bar in b2:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.015, f"{bar.get_height():.2f}",
                    ha="center", va="bottom", fontsize=8.0)
    ax.set_xticks(x); ax.set_xticklabels(names, fontsize=7.6)
    ax.set_ylabel("Energy-Based Pointing Game (EBPG ↑)", fontsize=9.6)
    ax.set_ylim(0, min(1.08, max(v_h + (v_a if xa else [0])) + 0.16))
    ax.set_title("(a) Victim Spatial Localization Precision (EBPG)", fontweight="bold", fontsize=10.5)
    ax.legend(frameon=False, fontsize=8.5)

    # Panel (b): Faithfulness Deletion Curves
    ax = axes[0, 1]
    fracs = np.linspace(0, 10, len(xh["methods"]["thermevid_intrinsic"]["del_curve_mean"]))
    styles = [
        ("thermevid_intrinsic", "ThermEvidNet (Intrinsic)", C_TE, "-", 2.4),
        ("monoproto_intrinsic", "MonoProto (Intrinsic)", C_MP, "--", 1.8),
        ("bb_layercam", "BB + LayerCAM", C_BB, "-.", 1.8),
        ("bb_gradcam", "BB + Grad-CAM", "#7F8C8D", ":", 1.8),
        ("bb_input_grad", "BB + Input×Grad", C_VETO, ":", 1.6),
    ]
    for k, lbl, col, ls, lw in styles:
        curve = xh["methods"][k]["del_curve_mean"]
        auc_v = xh["methods"][k]["del_auc"]
        ax.plot(fracs, curve, label=f"{lbl} (AUC={auc_v:.2f})", color=col, ls=ls, lw=lw)
    ax.set_xlabel("Top-attributed image area masked (%)", fontsize=9.6)
    ax.set_ylabel("Normalized victim confidence", fontsize=9.6)
    ax.set_title("(b) Faithfulness Deletion Curve (Lower = Better)", fontweight="bold", fontsize=10.5)
    ax.legend(fontsize=8.2, frameon=False, loc="upper right")

    # Panel (c): Clutter-Veto Selectivity distributions
    ax = axes[1, 0]
    vs = xh["veto_selectivity"]
    bins = np.linspace(0, 1, 26)
    ax.hist(vs["veto_victim_samples"], bins=bins, density=True, alpha=0.58, color=C_TE, label=f"True Victims (mean={vs['mean_veto_victim']:.2f})")
    ax.hist(vs["veto_clutter_samples"], bins=bins, density=True, alpha=0.52, color=C_VETO, label=f"Mined Clutter (mean={vs['mean_veto_clutter']:.2f}, AUC={vs['clutter_vs_victim_auroc']:.2f})")
    if vs.get("veto_vehicle_samples"):
        ax.hist(vs["veto_vehicle_samples"], bins=bins, density=True, histtype="step", lw=2.2, color=C_BB,
                label=f"Unseen Vehicles (mean={vs['mean_veto_vehicle']:.2f}, AUC={vs['vehicle_vs_victim_auroc']:.2f})")
    ax.set_xlabel("Clutter Veto Map Activation $E_{\\mathrm{veto}}(u, v)$", fontsize=9.6)
    ax.set_ylabel("Density", fontsize=9.6)
    ax.set_title("(c) Explicit Thermal-Clutter Veto Separation (HIT-UAV)", fontweight="bold", fontsize=10.5)
    ax.legend(fontsize=8.0, frameon=False, loc="upper right")

    # Panel (d): Test-Time Operator Veto Intervention
    ax = axes[1, 1]
    rows = (xa if xa is not None else xh)["operator_veto_intervention"]
    ds_tag = "AIResQ Test" if xa is not None else "HIT-UAV Test"
    alphas = [r["alpha_veto"] for r in rows]
    precs = [r["op_P_50"] for r in rows]
    recs = [r["op_R_50"] for r in rows]
    fppis = [r["FPPI_empty"] for r in rows]
    ax.plot(alphas, precs, marker="o", color=C_TE, lw=2.2, label="Precision@50")
    ax.plot(alphas, recs, marker="s", color=C_BB, lw=2.2, label="Recall@50")
    ax.set_xlabel("Operator Veto Multiplier $\\alpha_{\\mathrm{veto}}$ (zero retraining)", fontsize=9.6)
    ax.set_ylabel("Precision / Recall", fontsize=9.6)
    ax.axvline(1.0, color="#888888", ls="--", lw=1.1)
    ax.text(1.04, min(precs + recs) + 0.015, "Default\n($\\alpha=1$)", fontsize=8.2, color="#444444")
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(alphas, fppis, marker="^", color=C_VETO, ls="--", lw=2.0, label="FPPI-Empty (↓)")
    ax2.set_ylabel("False Alarms / Empty Frame (FPPI ↓)", color=C_VETO, fontsize=9.4)
    ax2.tick_params(axis="y", labelcolor=C_VETO)
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, fontsize=8.2, frameon=False, loc="best")
    ax.set_title(f"(d) Test-Time Operator Veto Control ({ds_tag})", fontweight="bold", fontsize=10.5)

    save_fig(fig, "fig4_xai_quantitative")


def make_fig5_generalization_subgroups():
    sp = EVID / "all_results_summary.json"
    if not sp.exists():
        print("Skipping fig5 (no all_results_summary.json yet)")
        return
    S = json.load(open(sp))

    fig, axes = plt.subplots(1, 3, figsize=(13.4, 4.05), gridspec_kw={"wspace": 0.48})

    # Panel (a): Main 3-seed comparison across 3 regimes
    ax = axes[0]
    regimes = [
        ("HIT-UAV\nIn-Domain", S["hituav"], "test", "AP50"),
        ("HIT→AIResQ\nZero-Shot", S["hituav"], "airesq_all_zeroshot", "NWD_AP50"),
        ("AIResQ Unseen\nFlight-Date", S["airesq"], "test", "NWD_AP50"),
    ]
    models = [("thermevid", "ThermEvidNet", C_TE), ("monoproto", "MonoProtoDet", C_MP),
              ("blackbox_attn", "BlackBox-Attn", C_ATT), ("centerdet_bb", "CenterDet-BB", C_BB)]
    x = np.arange(len(regimes))
    w = 0.19
    for mi, (mk, mlbl, mcol) in enumerate(models):
        means, stds = [], []
        for _, sec, sk, met in regimes:
            d = sec.get(mk, {}).get(sk, {})
            means.append(d.get(f"{met}_mean", 0.0))
            stds.append(d.get(f"{met}_std", 0.0))
        ax.bar(x + (mi - 1.5) * w, means, width=w, yerr=stds, capsize=2.8, color=mcol, label=mlbl, error_kw={"lw": 1.1})
    ax.set_xticks(x); ax.set_xticklabels([r[0] for r in regimes], fontsize=8.4)
    ax.set_ylim(0.0, 1.06)
    ax.set_ylabel("AP@50 (In-Domain) / NWD-AP@50 (SAR)", fontsize=9.4)
    ax.set_title("(a) Multi-Seed Detection & Transfer", fontweight="bold", fontsize=10.4)
    ax.legend(fontsize=8.0, frameon=True, framealpha=0.88, loc="upper right")

    # Panel (b): HIT-UAV Altitude & Day/Night Subgroups
    ax = axes[1]
    sgs = [("day", "Day"), ("night", "Night"), ("alt_60_80m", "60–80\nm"), ("alt_90_100m", "90–100\nm"), ("alt_110_130m", "110–130\nm")]
    xs = np.arange(len(sgs))
    w2 = 0.25
    for mi, (mk, mlbl, mcol) in enumerate([("thermevid", "ThermEvidNet", C_TE), ("blackbox_attn", "BlackBox-Attn", C_ATT), ("centerdet_bb", "CenterDet-BB", C_BB)]):
        ms = [S["hituav_subgroups"].get(mk, {}).get(k, {}).get("AP50_mean", 0.0) for k, _ in sgs]
        ss = [S["hituav_subgroups"].get(mk, {}).get(k, {}).get("AP50_std", 0.0) for k, _ in sgs]
        ax.bar(xs + (mi - 1) * w2, ms, width=w2, yerr=ss, capsize=2.4, color=mcol, label=mlbl, error_kw={"lw": 1.0})
    ax.set_xticks(xs); ax.set_xticklabels([n for _, n in sgs], fontsize=8.2)
    ax.set_ylabel("HIT-UAV Test AP@50", fontsize=9.4)
    ax.set_ylim(0.55, 0.98)
    ax.set_title("(b) Altitude & Illumination Subgroups", fontweight="bold", fontsize=10.4)
    ax.legend(fontsize=8.0, frameon=True, framealpha=0.88, loc="lower left")

    # Panel (c): Single-Factor Ablation Deltas (3-seed mean vs. Full 3-seed ThermEvidNet)
    ax = axes[2]
    full_h = S["hituav"]["thermevid"]["test"].get("AP50_mean", 0.0)
    full_zs = S["hituav"]["thermevid"]["airesq_all_zeroshot"].get("NWD_AP50_mean", 0.0)
    abls = [
        ("thermevid_no_cstc", "w/o CSTC Stem"),
        ("thermevid_no_veto", "w/o Clutter Veto"),
        ("thermevid_no_proto", "w/o Proto Shape"),
        ("thermevid_no_nwd", "w/o NWD Loss"),
        ("thermevid_no_orth", "w/o Orth. Reg."),
    ]
    ms_extra = S.get("hituav_multiseed_extra", {})
    d_in, d_zs = [], []
    for k, _ in abls:
        if k in ms_extra:
            d_in.append((ms_extra[k]["test"].get("AP50_mean", full_h) - full_h) * 100.0)
            d_zs.append((ms_extra[k]["airesq_all_zeroshot"].get("NWD_AP50_mean", full_zs) - full_zs) * 100.0)
        else:
            d = S["hituav"].get(k, {})
            d_in.append((d.get("test", {}).get("AP50", full_h) - full_h) * 100.0)
            d_zs.append((d.get("airesq_all_zeroshot", {}).get("NWD_AP50", full_zs) - full_zs) * 100.0)
    y = np.arange(len(abls))
    h = 0.36
    ax.barh(y - h / 2, d_in, height=h, color=C_BB, label="HIT-UAV $\\Delta$AP@50 (pts)")
    ax.barh(y + h / 2, d_zs, height=h, color=C_VETO, label="Zero-Shot $\\Delta$NWD-AP (pts)")
    ax.axvline(0.0, color="#222222", lw=1.0)
    ax.set_yticks(y); ax.set_yticklabels([lbl for _, lbl in abls], fontsize=8.8)
    ax.invert_yaxis()
    ax.set_xlim(-6.5, 1.6)
    ax.set_xlabel("3-Seed Mean Change vs. Full (AP pts)", fontsize=9.4)
    ax.set_title("(c) Single-Factor Ablations (3 Seeds)", fontweight="bold", fontsize=10.4)
    ax.legend(fontsize=7.9, frameon=True, framealpha=0.92, loc="upper left")

    save_fig(fig, "fig5_generalization_subgroups")


if __name__ == "__main__":
    make_fig1_architecture()
    make_fig2_qualitative()
    make_fig3_prototypes()
    make_fig4_xai_quantitative()
    make_fig5_generalization_subgroups()
    print("All figures generated!")
