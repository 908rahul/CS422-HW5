"""results.csv -> 4 plots.  Usage: python3 plot.py"""
import csv
from collections import defaultdict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from benchmark import SIZE_SWEEP_RANKS, RANK_SWEEP_BYTES

LABEL = {"ring": "Ring", "recdbl": "Recursive doubling", "swing": "Swing",
         "binary": "Binary tree", "binomial": "Binomial tree"}
rows = [dict(r, ranks=int(r["ranks"]), bytes=int(r["bytes"]), seconds=float(r["seconds"]))
        for r in csv.DictReader(open("results.csv"))]
for coll in ("allgather", "broadcast"):
    note = " (per-rank block)" if coll == "allgather" else ""
    for key, keep, xlabel, tag in (
        ("bytes", lambda r: r["ranks"] == SIZE_SWEEP_RANKS, f"Message size in bytes{note}, {SIZE_SWEEP_RANKS} ranks", "size"),
        ("ranks", lambda r: r["bytes"] == RANK_SWEEP_BYTES, f"Number of ranks, {RANK_SWEEP_BYTES >> 20} MB message{note}", "ranks"),
    ):
        series = defaultdict(list)
        for r in rows:
            if r["collective"] == coll and keep(r):
                series[r["algo"]].append((r[key], r["seconds"]))
        plt.figure(figsize=(6, 4))
        for algo, pts in series.items():
            plt.plot(*zip(*sorted(pts)), marker="o", label=LABEL[algo])
        plt.xscale("log", base=2); plt.yscale("log")
        plt.xlabel(xlabel); plt.ylabel("Completion time (s)")
        plt.title(f"{coll.capitalize()}: completion time"); plt.grid(True, which="both", alpha=.3)
        plt.legend(); plt.tight_layout(); plt.savefig(f"{coll}_vs_{tag}.png", dpi=150); plt.close()
        print("wrote", f"{coll}_vs_{tag}.png")
