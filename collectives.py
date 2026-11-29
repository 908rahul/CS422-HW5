"""Collective algorithms on torch.distributed (gloo) using isend / irecv / wait only."""
import torch.distributed as dist


def allgather_ring(inp, out, rank, size):
    """Ring AllGather.

    inp : this rank's block (n elements)
    out : flat buffer of size*n elements; afterwards block i holds rank i's input.

    Each of the size-1 steps, every rank forwards one block to its right
    neighbour and receives one from its left neighbour. Both operations are
    posted before waiting, so the ring cannot deadlock.
    """
    n = inp.numel()
    out[rank * n:(rank + 1) * n].copy_(inp)
    right, left = (rank + 1) % size, (rank - 1) % size
    for step in range(size - 1):
        send_blk = (rank - step) % size        # block we forward
        recv_blk = (rank - step - 1) % size    # block arriving from the left
        sreq = dist.isend(out[send_blk * n:(send_blk + 1) * n], right)
        rreq = dist.irecv(out[recv_blk * n:(recv_blk + 1) * n], left)
        sreq.wait()
        rreq.wait()
