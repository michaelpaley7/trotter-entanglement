"""Make all report figures (vector PDF) and the exponent table from the saved data."""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from common import FIGS, load  # noqa: E402

# Validated categorical palette (fixed order; see dataviz reference palette) + chrome/ink.
SLOTS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
INK, INK2, GRID, AXIS = "#0b0b0b", "#52514e", "#e1e0d9", "#c3c2b7"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": AXIS, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "lines.linewidth": 1.5,
    "lines.markersize": 4.5, "savefig.bbox": "tight", "axes.titlesize": 8.5, "axes.titleweight": "bold",
})
SERIES = [("aligned product", "aligned product", "o"), ("neel", "Néel product", "s"),
          ("random product", "random product", "^"), ("cat (GHZ-type)", "GHZ-type cat", "D"),
          ("interleaved", "interleaved (volume law)", "v"), ("haar", "Haar random", "P")]
COLOR = {k: SLOTS[i] for i, (k, _, _) in enumerate(SERIES)}
os.makedirs(FIGS, exist_ok=True)


def refline(ax, xs, x0, y0, slope, label):
    xs = np.array(xs, float)
    ax.plot(xs, y0 * (xs / x0) ** slope, ls=(0, (4, 3)), color=AXIS, lw=1, zorder=0)
    ax.text(xs[-1] * 1.03, y0 * (xs[-1] / x0) ** slope, label, color=INK2, fontsize=7, va="center")


# ---------------- Figure 1: scaling with n (mixed-field Ising, PF1, one step) ----------------
d = load("exp1_scaling.json")
DT = 0.02
fig, axs = plt.subplots(2, 2, figsize=(6.6, 4.9))
for ax, key, title in [(axs[0, 0], "l2_pf1", "(a) State error $\\|(S_1-U)\\psi\\|/\\delta t^2$"),
                       (axs[0, 1], "pf_pf1", "(b) Phase-free error $/\\delta t^2$")]:
    for kind, label, mk in SERIES:
        rs = [r for r in d["errors"] if r["model"] == "ising" and r["kind"] == kind]
        ax.plot([r["n"] for r in rs], [r[key] / DT**2 for r in rs], marker=mk, color=COLOR[kind], label=label,
                ls=(0, (3, 2)) if kind == "cat (GHZ-type)" else "-", zorder=4 if kind == "cat (GHZ-type)" else 3)
    refline(ax, [6, 16], 6, 2.0, 0.5, "$N^{1/2}$")
    refline(ax, [6, 16], 6, 8.5, 1.0, "$N$")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_title(title, loc="left")
    ax.set_xticks([4, 6, 8, 10, 12, 16]); ax.set_xticklabels(["4", "6", "8", "10", "12", "16"])
    ax.minorticks_off(); ax.set_xlabel("qubits $N$")
for ax, key, title in [(axs[1, 0], "mean_abs", "(c) Mean $|\\langle F\\rangle|$  (a global phase)"),
                       (axs[1, 1], "var", "(d) Spread $\\sqrt{\\mathrm{Var}\\,F}$  (the physical error)")]:
    for kind, label, mk in SERIES:
        rs = [r for r in d["order_params"] if r["model"] == "ising" and r["kind"] == kind]
        ys = np.array([r[key] for r in rs])
        if key == "var":
            ys = np.sqrt(ys)
        if key == "mean_abs" and np.all(ys < 1e-6):
            continue  # identically zero (Neel, cat): cannot appear on a log axis
        ax.plot([r["n"] for r in rs], ys, marker=mk, color=COLOR[kind], label=label,
                ls=(0, (3, 2)) if kind == "cat (GHZ-type)" else "-")
    if key == "var":
        refline(ax, [6, 20], 6, 1.6, 0.5, "$N^{1/2}$"); refline(ax, [6, 20], 6, 9.0, 1.0, "$N$")
    else:
        refline(ax, [6, 20], 6, 9.5, 1.0, "$N$"); refline(ax, [6, 20], 6, 0.75, 0.5, "$N^{1/2}$")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_title(title, loc="left")
    ax.set_xticks([4, 6, 8, 10, 14, 20]); ax.set_xticklabels(["4", "6", "8", "10", "14", "20"])
    ax.minorticks_off(); ax.set_xlabel("qubits $N$")
h, lab = axs[0, 0].get_legend_handles_labels()
fig.tight_layout(h_pad=1.6)
fig.subplots_adjust(top=0.87)
fig.legend(h, lab, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0), fontsize=7.5)
fig.savefig(os.path.join(FIGS, "fig1_scaling.pdf")); fig.savefig(os.path.join(FIGS, "fig1_scaling.png"), dpi=200)
plt.close(fig)

# ---------------- Figure 2: entanglement does not predict the error (n = 12) ----------------
e3 = load("exp3_entanglement.json")
GROUPS = [("product states", SLOTS[0], "o", lambda k: k in ("aligned product", "neel", "random product", "mps chi=1")),
          ("random MPS, subset-phase, Haar", SLOTS[1], "s",
           lambda k: (k.startswith("mps") and k != "mps chi=1") or k.startswith("subset") or k == "haar"),
          ("cats and interleaved states", SLOTS[2], "D", lambda k: k in ("cat (GHZ-type)", "interleaved", "interleaved cat"))]
fig, axs = plt.subplots(1, 3, figsize=(6.8, 2.35))
rs = [r for r in e3 if r["model"] == "ising"]
haar = np.mean([r["l2"] for r in rs if r["kind"] == "haar"])
for ax, key, title in [(axs[0], "l2", "(a) State error"), (axs[1], "pf", "(b) Phase-free error")]:
    for label, col, mk, sel in GROUPS:
        g = [r for r in rs if sel(r["kind"])]
        ax.scatter([r["S_half"] for r in g], [r[key] / haar for r in g], s=16, color=col, marker=mk,
                   edgecolor="white", linewidth=0.5, label=label, zorder=3)
    for kind, txt, off in [("aligned product", "aligned product", (6, -10)), ("cat (GHZ-type)", "GHZ-type cat", (7, -2))]:
        r = [x for x in rs if x["kind"] == kind][0]
        ax.annotate(txt, (r["S_half"], r[key] / haar), xytext=off, textcoords="offset points", fontsize=7, color=INK2)
    ax.axhline(1, color=AXIS, lw=1, ls=(0, (4, 3)), zorder=0)
    ax.set_xlabel("half-chain entanglement entropy (bits)"); ax.set_ylabel("error / Haar average")
    ax.set_title(title, loc="left"); ax.set_ylim(0, 3.8)
ax = axs[2]
for mi, (model, mk) in enumerate([("ising", "o"), ("heisenberg", "^")]):
    rr = [r for r in e3 if r["model"] == model]
    for key, col, pred in [("l2", SLOTS[0], lambda r: DT**2 * np.sqrt(r["mean_abs"] ** 2 + r["var"])),
                           ("pf", SLOTS[1], lambda r: DT**2 * np.sqrt(r["var"]))]:
        ax.scatter([pred(r) / DT**2 for r in rr], [r[key] / DT**2 for r in rr], s=12, marker=mk, color=col,
                   edgecolor="white", linewidth=0.4, zorder=3,
                   label=("state error" if key == "l2" else "phase-free") + (" (Ising)" if model == "ising" else " (Heis.)"))
lim = [1.5, 40]
ax.plot(lim, lim, color=AXIS, lw=1, ls=(0, (4, 3)), zorder=0)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lim); ax.set_ylim(lim)
ax.minorticks_off(); ax.set_xticks([2, 5, 10, 20]); ax.set_yticks([2, 5, 10, 20])
ax.set_xticklabels(["2", "5", "10", "20"]); ax.set_yticklabels(["2", "5", "10", "20"])
ax.set_xlabel("leading-order prediction $/\\delta t^2$"); ax.set_ylabel("measured $/\\delta t^2$")
ax.set_title("(c) Theory vs. simulation", loc="left"); ax.legend(fontsize=6, loc="upper left", handletextpad=0.2)
h, lab = axs[0].get_legend_handles_labels()
fig.tight_layout(w_pad=1.2)
fig.subplots_adjust(bottom=0.30)
fig.legend(h, lab, loc="lower left", ncol=3, bbox_to_anchor=(0.05, 0.0), fontsize=7, handletextpad=0.2)
fig.savefig(os.path.join(FIGS, "fig2_entanglement.pdf")); fig.savefig(os.path.join(FIGS, "fig2_entanglement.png"), dpi=200)
plt.close(fig)

# ---------------- Figure 3: finite time (t = 1) and the preprint's bound ----------------
e2 = load("exp2_finite_time.json")
e4 = load("exp4_preprint.json")
fig, axs = plt.subplots(1, 3, figsize=(6.8, 2.2), gridspec_kw=dict(width_ratios=[1, 1, 1.05]))
KS = [("aligned product", "aligned"), ("neel", "Néel"), ("random product", "random"),
      ("cat (GHZ-type)", "GHZ cat"), ("haar", "Haar")]
for ax, model, title in [(axs[0], "ising", "(a) Mixed-field Ising, $t=1$"), (axs[1], "heisenberg", "(b) Heisenberg, $t=1$")]:
    x = np.arange(len(KS))
    l2 = [np.mean([r["l2"] for r in e2 if r["model"] == model and r["n"] == 14 and r["kind"] == k and r["order"] == 1]) for k, _ in KS]
    pf = [np.mean([r["pf"] for r in e2 if r["model"] == model and r["n"] == 14 and r["kind"] == k and r["order"] == 1]) for k, _ in KS]
    ax.bar(x - 0.19, l2, width=0.36, color=SLOTS[0], label="state error", zorder=3)
    ax.bar(x + 0.19, pf, width=0.36, color=SLOTS[1], label="phase-free", zorder=3)
    ax.set_xticks(x); ax.set_xticklabels([lbl for _, lbl in KS], fontsize=6.5, rotation=30, ha="right", rotation_mode="anchor")
    ax.set_title(title, loc="left"); ax.grid(axis="x", visible=False)
    ax.set_ylabel("error after 50 PF1 steps")
axs[0].set_ylim(0, 0.085)  # Reserve space above the bars for the legend.
axs[0].legend(fontsize=6.5, loc="upper right")
ax = axs[2]
for (model, kind, col, lbl) in [("ising", "aligned product", SLOTS[0], "Ising, aligned"), ("heisenberg", "neel", SLOTS[1], "Heisenberg, Néel")]:
    rr = sorted([r for r in e4["a"] if r["model"] == model and r["kind"] == kind and r["n"] == 12], key=lambda r: r["t"])
    ax.plot([r["t"] for r in rr], [r["pf"] for r in rr], color=col, marker="o", ms=3, label=lbl + " (measured)")
bb = sorted([r for r in e4["a"] if r["model"] == "ising" and r["kind"] == "aligned product" and r["n"] == 12], key=lambda r: r["t"])
ax.plot([r["t"] for r in bb], [r["bound"] for r in bb], color=INK2, ls=(0, (4, 3)), lw=1.2, label="Thm 3.1(a) bound")
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("time step $t$ (one step)"); ax.set_ylabel("phase-free error")
ax.set_title("(c) Preprint bound, $S_{\\max}=0$", loc="left"); ax.legend(fontsize=6, loc="upper left")
fig.tight_layout(w_pad=1.0)
fig.savefig(os.path.join(FIGS, "fig3_finite_time_preprint.pdf")); fig.savefig(os.path.join(FIGS, "fig3_finite_time_preprint.png"), dpi=200)
plt.close(fig)

# ---------------- Table: fitted exponents (n = 8..16) ----------------
lines = []
for kind, label, _ in SERIES:
    cells = []
    for model in ["ising", "heisenberg"]:
        rs = [r for r in d["errors"] if r["model"] == model and r["kind"] == kind and r["n"] >= 8]
        ns = np.log([r["n"] for r in rs])
        for key in ["l2_pf1", "pf_pf1", "l2_pf2", "pf_pf2"]:
            cells.append(np.polyfit(ns, np.log([r[key] for r in rs]), 1)[0])
    lines.append(label.replace("Néel", "N\\'eel") + " & " + " & ".join(f"{c:.2f}" for c in cells) + r" \\")
with open(os.path.join(FIGS, "table_exponents.tex"), "w") as f:
    f.write("\n".join(lines) + "\n")
print("\n".join(lines))
