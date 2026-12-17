import glob
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

files = sorted(glob.glob("boid_benchmarks_*.csv"))
if not files:
    raise FileNotFoundError("No boid_benchmarks_*.csv found in this folder.")
df = pd.read_csv(files[-1])
gpu_label = df["GPU"].iloc[0].strip()
cpu_label = df["CPU"].iloc[0].strip()

# Unified publication styling across all 5 figures
plt.style.use("seaborn-v0_8-whitegrid")
plt.rcParams.update({
    "figure.figsize": (8.5, 5.0),
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 9.5,
    "legend.frameon": True,
    "legend.facecolor": "white",
    "legend.framealpha": 0.92,
    "lines.linewidth": 2.2,
    "lines.markersize": 6.5,
})

BEHAVIOR_STYLE = {
    "AirFlock":   {"color": "#1f77b4", "marker": "o", "label": "AirFlock (3D Volume)"},
    "GroundHerd": {"color": "#d95f02", "marker": "s", "label": "GroundHerd (2D Terrain)"},
}

def format_boid_ticks(ax, counts):
    ax.set_xscale("log", base=2)
    ax.set_xticks(counts)
    ax.set_xticklabels([f"{n // 1024}k" if n >= 1024 else str(n) for n in counts])
    ax.xaxis.set_minor_locator(ticker.NullLocator())

# =========================================================
# FIGURE 1: Dataset Size Scaling (AirFlock, Log-Log)
# =========================================================
ds = df[(df["SweepType"] == "DatasetSize") & (df["BehaviorMode"] == "AirFlock")]
all_counts = sorted(ds["BoidCount"].unique())

fig, ax = plt.subplots()
mode_styles = [
    ("CPUSequential",  "CPU Sequential (1T)",        "o", "#d62728"),
    ("CPUParallel",    "CPU Parallel (16T)",         "v", "#ff7f0e"),
    ("GPUNaive",       "GPU Naive O(N²)",            "s", "#9467bd"),
    ("GPUTiled",       "GPU Tiled LDS O(N²)",        "^", "#2ca02c"),
    ("GPUSpatialGrid", "GPU Spatial Grid (32³ Hash)", "D", "#1f77b4"),
]
for mode, label, marker, color in mode_styles:
    sub = ds[ds["ComputeMode"] == mode].sort_values("BoidCount")
    if not sub.empty:
        ax.plot(sub["BoidCount"], sub["AvgMs"], marker=marker, color=color, label=label)

format_boid_ticks(ax, all_counts)
ax.set_yscale("log")
ax.axhline(16.67, color="#444444", linestyle="--", linewidth=1.3, label="60 FPS Target (16.67 ms)")
ax.set_xlabel(r"Number of Boids ($N$, $\log_2$ scale)")
ax.set_ylabel("Average Frame Time (ms, log scale)")
ax.set_title(f"Dataset Size Scaling: CPU vs. GPU ({gpu_label})")
ax.legend(loc="upper left")
fig.tight_layout()
fig.savefig("fig1_dataset_scaling.png", dpi=300)
plt.close(fig)

# =========================================================
# FIGURES 2 & 3: CPU Strong Scaling (Speedup & Efficiency)
# =========================================================
ct = df[df["SweepType"] == "CPUThreads"]
n_cpu = int(ct["BoidCount"].iloc[0])
threads_ref = sorted(ct[ct["ComputeMode"] == "CPUParallel"]["Threads"].unique())

fig_s, ax_s = plt.subplots()
fig_e, ax_e = plt.subplots()

ax_s.plot(threads_ref, threads_ref, linestyle="--", color="#666666", linewidth=1.4, label="Ideal Linear Speedup (S = p)")
ax_e.axhline(100.0, linestyle="--", color="#666666", linewidth=1.4, label="Ideal Efficiency (100%)")

print(f"\n=== CPU STRONG SCALING SUMMARY (N = {n_cpu:,}, {cpu_label}) ===")
for beh in ["AirFlock", "GroundHerd"]:
    st = BEHAVIOR_STYLE[beh]
    sub = ct[ct["BehaviorMode"] == beh]
    t_seq = sub[sub["ComputeMode"] == "CPUSequential"]["AvgMs"].values[0]
    par = sub[sub["ComputeMode"] == "CPUParallel"].sort_values("Threads")

    ps = par["Threads"].values
    ts = par["AvgMs"].values
    speedups = [t_seq / t for t in ts]
    effs = [(s / p) * 100.0 for s, p in zip(speedups, ps)]

    ax_s.plot(ps, speedups, marker=st["marker"], color=st["color"], label=st["label"])
    ax_e.plot(ps, effs, marker=st["marker"], color=st["color"], label=st["label"])

    print(f"\nBehavior: {beh} (T_seq = {t_seq:.3f} ms)")
    print(f"{'Threads (p)':>11} | {'T_p (ms)':>9} | {'Speedup S_p':>11} | {'Efficiency E_p':>14} | {'Karp-Flatt e':>12}")
    print("-" * 68)
    for p, t, s, e_pct in zip(ps, ts, speedups, effs):
        kf = ((1.0 / s) - (1.0 / p)) / (1.0 - (1.0 / p)) if p > 1 else float("nan")
        kf_str = f"{kf:.4f}" if p > 1 else "N/A"
        print(f"{p:11d} | {t:9.3f} | {s:10.2f}x | {e_pct:13.1f}% | {kf_str:>12}")

for ax_tmp in (ax_s, ax_e):
    ax_tmp.axvline(8, color="#d62728", linestyle=":", linewidth=1.5, alpha=0.8, label="Physical Core Limit (8 Cores)")
    ax_tmp.set_xticks(threads_ref)
    ax_tmp.set_xlabel("CPU Threads (p)")

ax_s.set_ylabel(r"Speedup ($S_p = T_{\mathrm{seq}} / T_p$)")
ax_s.set_title(f"CPU Strong Scaling Speedup (N = {n_cpu:,})")
ax_s.legend(loc="upper left")
fig_s.tight_layout()
fig_s.savefig("fig2_cpu_speedup.png", dpi=300)
plt.close(fig_s)

ax_e.set_ylabel(r"Parallel Efficiency ($E_p = S_p / p$, %)")
ax_e.set_title(f"CPU Parallel Efficiency vs. Thread Count (N = {n_cpu:,})")
ax_e.set_ylim(0, 115)
ax_e.legend(loc="lower left")
fig_e.tight_layout()
fig_e.savefig("fig3_cpu_efficiency.png", dpi=300)
plt.close(fig_e)

# =========================================================
# FIGURE 4: GPU Thread-Group Size Scaling (GPUTiled)
# =========================================================
gg = df[df["SweepType"] == "GPUGroupSize"]
n_gpu = int(gg["BoidCount"].iloc[0])
group_ticks = sorted(gg["Threads"].unique())

fig, ax = plt.subplots()
for beh in ["AirFlock", "GroundHerd"]:
    st = BEHAVIOR_STYLE[beh]
    sub = gg[gg["BehaviorMode"] == beh].sort_values("Threads")
    ax.plot(sub["Threads"], sub["AvgMs"], marker=st["marker"], color=st["color"], label=st["label"])

ax.set_xscale("log", base=2)
ax.set_xticks(group_ticks)
ax.set_xticklabels([str(int(g)) for g in group_ticks])
ax.xaxis.set_minor_locator(ticker.NullLocator())
ax.axhline(16.67, color="#444444", linestyle="--", linewidth=1.3, label="60 FPS Target (16.67 ms)")
ax.set_xlabel("GPU Threads per Workgroup (numthreads)")
ax.set_ylabel("Average Frame Time (ms)")
ax.set_title(f"GPU Shared-Memory Tiled Scaling by Workgroup Size (N = {n_gpu:,})")
ax.set_ylim(15.0, 19.6)
ax.legend(loc="upper center", ncol=2)
fig.tight_layout()
fig.savefig("fig4_gpu_group_size.png", dpi=300)
plt.close(fig)

# =========================================================
# FIGURE 5: 3D Aerial vs. 2D Ground Manifold (GPUSpatialGrid)
# =========================================================
sp = df[(df["SweepType"] == "DatasetSize") & (df["ComputeMode"] == "GPUSpatialGrid")]
sp_counts = sorted(sp["BoidCount"].unique())

fig, ax = plt.subplots()
for beh in ["AirFlock", "GroundHerd"]:
    st = BEHAVIOR_STYLE[beh]
    sub = sp[sp["BehaviorMode"] == beh].sort_values("BoidCount")
    ax.plot(sub["BoidCount"], sub["AvgMs"], marker=st["marker"], color=st["color"], label=st["label"])

format_boid_ticks(ax, sp_counts)
ax.axhline(16.67, color="#444444", linestyle="--", linewidth=1.3, label="60 FPS Target (16.67 ms)")
ax.set_xlabel(r"Number of Boids ($N$, $\log_2$ scale)")
ax.set_ylabel("Average Frame Time (ms)")
ax.set_title("Spatial Hash Scaling: 3D Aerial Flock vs. 2D Terrain Manifold")
ax.legend(loc="upper left")
fig.tight_layout()
fig.savefig("fig5_air_vs_ground.png", dpi=300)
plt.close(fig)

print(f"\nGenerated 5 visually aligned figures (300 DPI) from {files[-1]}")