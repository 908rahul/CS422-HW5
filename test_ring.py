"""Correctness + timing for ring AllGather.  Usage: python3 test_ring.py"""
import os, time, statistics
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from collectives import allgather_ring

RANKS = [2, 3, 4, 5, 6, 7, 8]
BYTES = [4, 1 << 10, 1 << 16, 1 << 20]      # per-rank block size
TIMING_BYTES = [1 << 10, 1 << 16, 1 << 20, 1 << 24]


def worker(rank, size, port, q):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=size)
    results = []
    for nbytes in BYTES:                       # correctness
        n = nbytes // 4
        inp = torch.full((n,), float(rank))
        out = torch.full((size * n,), -1.0)
        allgather_ring(inp, out, rank, size)
        expect = torch.arange(size, dtype=torch.float32).repeat_interleave(n)
        results.append(("correct", nbytes, bool(torch.equal(out, expect))))
    for nbytes in TIMING_BYTES:                # timing: slowest rank, median of 10
        n = nbytes // 4
        inp, out = torch.full((n,), float(rank)), torch.zeros(size * n)
        ts = []
        for i in range(12):
            dist.barrier()
            t0 = time.perf_counter()
            allgather_ring(inp, out, rank, size)
            dt = torch.tensor([time.perf_counter() - t0], dtype=torch.float64)
            dist.all_reduce(dt, op=dist.ReduceOp.MAX)
            if i >= 2:
                ts.append(dt.item())
        results.append(("time", nbytes, statistics.median(ts)))
    gathered = [None] * size
    dist.all_gather_object(gathered, results)
    if rank == 0:
        q.put(gathered)
    dist.destroy_process_group()


def main():
    ctx = mp.get_context("spawn")
    print("== Correctness (all ranks must match expected output) ==")
    timing = {}
    all_ok = True
    for i, p in enumerate(RANKS):
        q = ctx.SimpleQueue()
        mp.spawn(worker, args=(p, 29600 + i, q), nprocs=p, join=True)
        g = q.get()
        ok = all(r[2] for per_rank in g for r in per_rank if r[0] == "correct")
        all_ok &= ok
        print(f"  ranks={p}: {'PASS' if ok else 'FAIL'}  (block sizes {BYTES} bytes)")
        timing[p] = {r[1]: r[2] for r in g[0] if r[0] == "time"}
    print("\n== Timing: completion time in ms (per-rank block size across, ranks down) ==")
    print("ranks | " + " | ".join(f"{b:>9}B" for b in TIMING_BYTES))
    for p in RANKS:
        print(f"{p:>5} | " + " | ".join(f"{timing[p][b]*1e3:>10.3f}" for b in TIMING_BYTES))
    print("\nALL PASS" if all_ok else "\nFAILURES")


if __name__ == "__main__":
    main()
