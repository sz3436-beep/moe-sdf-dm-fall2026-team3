import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#666666", "axes.labelcolor": "#191919", "xtick.color": "#666666",
                     "ytick.color": "#666666", "pdf.fonttype": 42})
BLUE, ORANGE, GRID = "#257de0", "#f47230", "#e6e6e6"
K = [128, 256, 512]
moe_cd, mlp_cd = [6.03, 4.98, 5.60], [6.03, 5.11, 6.18]
moe_lat, mlp_lat = [12.2, 24.7, 48.5], [0.70, 0.65, 0.63]
fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.3), constrained_layout=True)
for ax in axes:
    ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
    ax.set_xscale("log", base=2); ax.set_xticks(K); ax.set_xlim(100, 650); ax.set_xticklabels(K); ax.set_xlabel("number of experts $K$")
ax = axes[0]; ax.set_xticks([128, 512]); ax.set_xticklabels([128, 512])
for y, c, m, lab in [(moe_cd, BLUE, "o", "MoE-SDF"), (mlp_cd, ORANGE, "s", "MLP (param.-matched)")]:
    ax.plot([K[0], K[2]], [y[0], y[2]], color=c, lw=1.5, ls="-")
    ax.plot([K[0], K[2]], [y[0], y[2]], m, color=c, ms=5, label=lab)
ax.set_ylabel(r"Chamfer-$L_1$ ($\times10^{-3}$)"); ax.set_title("(a) accuracy", loc="left", fontsize=8)
ax.legend(frameon=False, fontsize=7, loc="center left")
ax = axes[1]
ax.plot(K, moe_lat, "-o", color=BLUE, lw=1.5, ms=5, label="MoE-SDF")
ax.plot(K, mlp_lat, "-s", color=ORANGE, lw=1.5, ms=5, label="MLP (param.-matched)")
ax.set_yscale("log"); ax.set_ylabel("query latency (ms, 4096 pts)"); ax.set_title("(b) cost", loc="left", fontsize=8)
for k, v in zip(K, moe_lat): ax.annotate(f"{v:g}", (k, v), textcoords="offset points", xytext=(0, 5), ha="center", fontsize=7, color="#191919")
fig.savefig("docs/figures/ksweep.pdf"); fig.savefig("docs/figures/ksweep.png", dpi=200)
