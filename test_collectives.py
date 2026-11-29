"""Correctness tests for all AllGather and Broadcast algorithms.  Usage: python3 test_collectives.py"""
import os
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from collectives import ALLGATHER, BROADCAST

BLOCK_BYTES = [4, 1 << 10, 1 << 16, 1 << 20]
POW2 = [2, 4, 8, 16]
ANY = [2, 3, 4, 5, 6, 7, 8]


def worker(rank, size, port, q):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=size)
    res = {}
    pow2 = size & (size - 1) == 0
    for nbytes in BLOCK_BYTES:
        n = nbytes // 4
        for name, fn in ALLGATHER.items():
            if name != "ring" and not pow2:
                continue
            inp, out = torch.full((n,), float(rank)), torch.full((size * n,), -1.0)
            fn(inp, out, rank, size)
            exp = torch.arange(size, dtype=torch.float32).repeat_interleave(n)
            res[("allgather", name, nbytes)] = bool(torch.equal(out, exp))
        for name, fn in BROADCAST.items():
            for root in sorted({0, size - 1, size // 2}):       # non-zero roots too
                buf = torch.full((n,), 7.0) if rank == root else torch.full((n,), -1.0)
                fn(buf, rank, size, root)
                res[("broadcast", f"{name}/root{root}", nbytes)] = bool(torch.all(buf == 7.0))
    gathered = [None] * size
    dist.all_gather_object(gathered, res)
    if rank == 0:
        q.put(gathered)
    dist.destroy_process_group()


def main():
    ctx, ok_all = mp.get_context("spawn"), True
    for i, p in enumerate(ANY + [16]):
        q = ctx.SimpleQueue()
        mp.spawn(worker, args=(p, 29700 + i, q), nprocs=p, join=True)
        g = q.get()
        names = sorted({(c, a) for (c, a, _) in g[0]})
        print(f"ranks={p}")
        for coll, algo in names:
            ok = all(v for per in g for (c, a, _), v in per.items() if (c, a) == (coll, algo))
            ok_all &= ok
            print(f"   {coll:9s} {algo:16s} {'PASS' if ok else 'FAIL'}")
    print("\nALL PASS" if ok_all else "\nFAILURES")


if __name__ == "__main__":
    main()
