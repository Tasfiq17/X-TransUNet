"""Regenerates the chart figures of the X-TransUNet manuscript as vector PDFs
from results/results.json.  Usage: python make_figures.py <out_dir>"""
import json, sys, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

matplotlib.rcParams.update({
    "pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "DejaVu Sans",
    "font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.linewidth": 0.7,
    "axes.spines.top": False, "axes.spines.right": False,
})
# Okabe-Ito colour-blind-safe palette
BLUE, ORANGE, GREEN, VERM, PURPLE = "#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7"
out = sys.argv[1] if len(sys.argv) > 1 else "."
os.makedirs(out, exist_ok=True)
R = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "results.json")))
HERE = os.path.dirname(os.path.abspath(__file__))
CR = json.load(open(os.path.join(HERE, "results", "central_reset_results.json")))     # optimizer-matched centralized arm
AU = json.load(open(os.path.join(HERE, "results", "audit_v2_summary.json")))          # per-head attention, Grad-CAM controls
W, H = 3.5, 2.5

def save(fig, name):
    fig.savefig(os.path.join(out, name + ".pdf"), bbox_inches="tight"); plt.close(fig)

# --- rounds 1..15 (untrained round-0 checkpoint is not plotted) ---
rounds = sorted(int(k) for k in R["fed_by_round"]["dice"])
dice = [R["fed_by_round"]["dice"][str(r)] for r in rounds]
iou = [R["fed_by_round"]["iou"][str(r)] for r in rounds]
fig, ax = plt.subplots(figsize=(W, H))
ax.plot(rounds, dice, "o-", color=BLUE, ms=3.2, lw=1.2, label="Dice")
ax.plot(rounds, iou, "s--", color=ORANGE, ms=3.2, lw=1.2, label="IoU")
ax.set_xlabel("Federated communication round"); ax.set_ylabel("Score (pooled validation set)")
ax.set_ylim(0.78, 1.0); ax.set_xticks([1, 3, 5, 7, 9, 11, 13, 15]); ax.grid(alpha=0.3, lw=0.4)
ax.legend(loc="lower right", frameon=False)
save(fig, "dice_iou_rounds")

# --- repeated seeded runs: four arms x five seeds ---
RP = json.load(open(os.path.join(HERE, "results", "final_results_repeats.json")))
p = R["primary_run_round15"]
ARMS = ["fed", "central", "central_reset", "ablation"]
ARMC = {"fed": BLUE, "central": ORANGE, "central_reset": GREEN, "ablation": PURPLE}
ARML = {"fed": "Federated", "central": "Centralized", "central_reset": "Centralized,\nAdam reset", "ablation": "Federated,\nno ViT"}
def arm_vals(key, arm):
    src = CR["indomain_summary"][key] if arm == "central_reset" else RP["summary"][key]
    return np.array(src[arm]["values"])
fig, axs = plt.subplots(2, 1, figsize=(W * 1.15, H * 1.3), sharex=True)
for ax, key, ttl in [(axs[0], "dice_batch", "Dice"), (axs[1], "iou_batch", "IoU")]:
    lo, hi = 1, 0
    for k, arm in enumerate(ARMS):
        v = arm_vals(key, arm); m, sd = v.mean(), v.std(ddof=1)
        jit = np.linspace(-0.18, 0.18, len(v))
        ax.plot(k + jit, v, "o", color=ARMC[arm], ms=3.6, alpha=0.9)
        ax.hlines(m, k - 0.3, k + 0.3, color="k", lw=1.1); ax.vlines(k + 0.33, m - sd, m + sd, color="k", lw=0.9)
        ax.annotate(f"{m:.4f}", (k + 0.33, m), textcoords="offset points", xytext=(4, 0), ha="left", va="center", fontsize=6.0)
        lo, hi = min(lo, v.min()), max(hi, v.max())
    pv = p["dice" if key == "dice_batch" else "iou"]
    ax.plot([-0.5], [pv], "D", mfc="white", mec="k", ms=4.2)
    lo, hi = min(lo, pv), max(hi, pv); pad = (hi - lo) * 0.12
    ax.set_ylim(lo - pad, hi + pad); ax.grid(axis="y", alpha=0.3, lw=0.4); ax.set_ylabel(f"Round-15 {ttl}")
axs[1].set_xticks(range(4)); axs[1].set_xticklabels([ARML[a] for a in ARMS], fontsize=6.8); axs[1].set_xlim(-0.8, 3.9)
fig.tight_layout(); save(fig, "multiseed")

# --- per-client dot plot ---
pc = R["per_client_round15"]
fig, ax = plt.subplots(figsize=(W * 0.85, H))
for i, (k, lab) in enumerate([("montgomery_n28", "Montgomery\n(Client 0, n = 28)"), ("shenzhen_n114", "Shenzhen\n(Client 1, n = 114)")]):
    for j, (m, c, mk) in enumerate([("dice", BLUE, "o"), ("iou", ORANGE, "s")]):
        v = pc[k][m]
        ax.plot(i, v, mk, color=c, ms=6, label=m.capitalize() if i == 0 else None)
        ax.annotate(f"{v:.3f}", (i, v), textcoords="offset points", xytext=(12, -3), fontsize=7)
ax.set_xticks([0, 1]); ax.set_xticklabels(["Montgomery\n(Client 0, n = 28)", "Shenzhen\n(Client 1, n = 114)"])
ax.set_xlim(-0.5, 1.6); ax.set_ylim(0.90, 0.99); ax.set_ylabel("Round-15 score")
ax.grid(axis="y", alpha=0.3, lw=0.4); ax.legend(frameon=False, loc="upper right", ncol=2)
save(fig, "per_client")

# --- in-mask fractions ---
xr = R["xai_rounds"]
att = R["attention_in_mask"]["values"]; g2 = R["gradcam_dec2_in_mask"]["values"]; g4 = R["gradcam_dec4_in_mask"]["values"]; chance = R["lung_area_fraction_chance_level"]
fig, ax = plt.subplots(figsize=(W, H))
ax.plot(xr, g2, "o-", color=VERM, ms=3.5, lw=1.2, label="Grad-CAM, dec_conv2 (28×28)")
ax.plot(xr, g4, "s-", color=PURPLE, ms=3.5, lw=1.2, label="Grad-CAM, dec_conv4 (112×112)")
ax.set_xlabel("Federated communication round"); ax.set_ylabel("In-mask activation fraction")
ax.set_xticks(xr); ax.set_ylim(0.62, 0.84); ax.grid(alpha=0.3, lw=0.4); ax.legend(frameon=False, loc="center right")
save(fig, "gradcam_layer_comparison")

# --- excess over the shuffled control: every signal, resolution-matched (replaces the per-round plot; per-round values are in Table 5) ---
SB = AU["summary_by_arm"]
rows = [("Attention, head-averaged (7x7)", "attention_avg_real_minus_shuffled", ["fed", "central", "central_reset"]),
        ("Attention, best head, held-out half (7x7)", "heads_best_heldout_excess", ["fed", "central", "central_reset"]),
        ("Grad-CAM, layer4 (7x7)", "gc_layer4_native7_real_minus_shuffled", ARMS),
        ("Grad-CAM, dec_conv4 pooled to 7x7", "gc_dec4_pooled7_real_minus_shuffled", ARMS),
        ("Grad-CAM, dec_conv2 (28x28)", "gc_dec2_native28_real_minus_shuffled", ["fed", "central", "central_reset", "ablation"]),
        ("Grad-CAM, dec_conv4 (112x112)", "gc_dec4_native112_real_minus_shuffled", ARMS)]
fig, ax = plt.subplots(figsize=(W * 1.15, H * 1.35))
for i, (lab, key, arms) in enumerate(rows):
    for j, arm in enumerate(ARMS):
        if arm not in arms or key not in SB[arm]: continue
        v = 100 * np.array(SB[arm][key]["values"]); y = i + (j - 1.5) * 0.17
        ax.plot(v, y + np.linspace(-0.03, 0.03, len(v)), "o", color=ARMC[arm], ms=2.8, alpha=0.85, label=ARML[arm].replace("\n", " ") if i == 2 else None)
        ax.vlines(v.mean(), y - 0.07, y + 0.07, color="k", lw=1.0)
ax.axvline(0, color="0.4", ls=":", lw=1.0)
ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows], fontsize=6.6); ax.invert_yaxis()
ax.set_xlabel("In-mask fraction, real minus shuffled control (percentage points)")
ax.grid(axis="x", alpha=0.3, lw=0.4)
ax.legend(frameon=False, loc="upper right", fontsize=6.3, title="Training arm (dots = seeds, bar = mean)", title_fontsize=6.3)
save(fig, "complementarity")

# --- COVID-QU-Ex: Dice by class and arm (five seeded runs each) ---
C = RP["covidqu_ex_test"]["per_model"]
groups = [("Overall", None), ("COVID-19", "COVID-19"), ("Non-COVID", "Non-COVID"), ("Normal", "Normal")]
def cov_vals(arm, cls):
    if arm == "central_reset":   # per-class values were computed in the same session as the class labels (aligned)
        if cls is None: return np.array(CR["external"]["covid"]["mean_dice"]["per_arm"]["central_reset"]["values"])
        return np.array(CR["external"]["covid"]["by_class_mean_dice"][cls]["central_reset"]["values"])
    return np.array([C[f"{arm}_seed{s}"]["dice"] if cls is None else C[f"{arm}_seed{s}"]["by_class"][cls]["dice"] for s in range(5)])
fig, ax = plt.subplots(figsize=(W * 1.7, H))
for g, (lab, cls) in enumerate(groups):
    for k, arm in enumerate(ARMS):
        v = cov_vals(arm, cls)
        x = g + (k - 1.5) * 0.2; jit = np.linspace(-0.05, 0.05, 5)
        ax.plot(x + jit, v, "o", color=ARMC[arm], ms=3.0, alpha=0.9, label=ARML[arm].replace("\n", " ") if g == 0 else None)
        ax.hlines(v.mean(), x - 0.09, x + 0.09, color="k", lw=1.1)
ax.set_xticks(range(4)); ax.set_xticklabels([f"{l}\n(n = {2395 if c=='COVID-19' else 2253 if c=='Non-COVID' else 2140 if c=='Normal' else 6788})" for l, c in groups])
ax.set_ylabel("Per-image Dice (COVID-QU-Ex test)"); ax.set_ylim(0.68, 1.0); ax.grid(axis="y", alpha=0.3, lw=0.4)
ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4, fontsize=6.3)
save(fig, "covidqu")
print("done ->", out)
