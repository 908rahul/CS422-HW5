"""Benchmark all algorithms -> results.csv.  Usage: python3 benchmark.py
Sweep 1: message size 1 KB..16 MB at 8 ranks.  Sweep 2: ranks 2,4,8,16 at 1 MB.
Time = slowest rank's time for one call, median of ITERS runs after WARMUP runs."""
import csv, os, statistics, time
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from collectives import ALLGATHER, BROADCAST

ITERS, WARMUP = 10, 2
SIZES = [1 << e for e in range(10, 25, 2)]      # 1 KB, 4 KB, ... 16 MB
SIZE_SWEEP_RANKS = 8
RANK_SWEEP = [2, 4, 8, 16]
RANK_SWEEP_BYTES = 1 << 20


def worker(rank, size, port, jobs, q):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=size)
    rows = []
    for coll, algo, nbytes in jobs:
        n = nbytes // 4
        if coll == "allgather":
            fn, inp, out = ALLGATHER[algo], torch.full((n,), float(rank)), torch.zeros(size * n)
            run = lambda: fn(inp, out, rank, size)
        else:
            fn, buf = BROADCAST[algo], torch.full((n,), 7.0 if rank == 0 else 0.0)
            run = lambda: fn(buf, rank, size, 0)
        ts = []
        for i in range(WARMUP + ITERS):
            dist.barrier()
            t0 = time.perf_counter()
            run()
            dt = torch.tensor([time.perf_counter() - t0], dtype=torch.float64)
            dist.all_reduce(dt, op=dist.ReduceOp.MAX)
            if i >= WARMUP:
                ts.append(dt.item())
        rows.append((coll, algo, size, nbytes, statistics.median(ts)))
    if rank == 0:
        q.put(rows)
    dist.barrier()
    dist.destroy_process_group()


def jobs_for(sizes):
    return [(c, a, b) for b in sizes for c, tbl in (("allgather", ALLGATHER), ("broadcast", BROADCAST)) for a in tbl]


def run_config(size, jobs, port):
    q = mp.get_context("spawn").SimpleQueue()
    mp.spawn(worker, args=(size, port, jobs, q), nprocs=size, join=True)
    return q.get()


def main():
    rows = run_config(SIZE_SWEEP_RANKS, jobs_for(SIZES), 29800)
    for i, p in enumerate(RANK_SWEEP):
        if p != SIZE_SWEEP_RANKS:
            rows += run_config(p, jobs_for([RANK_SWEEP_BYTES]), 29801 + i)
    with open("results.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["collective", "algo", "ranks", "bytes", "seconds"])
        w.writerows(rows)
    print("wrote results.csv with", len(rows), "rows")


if __name__ == "__main__":
    main()
