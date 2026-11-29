"""Collective algorithms on torch.distributed (gloo) using isend / irecv / wait only."""
import torch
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


def _is_pow2(p):
    return p > 0 and (p & (p - 1)) == 0


def allgather_recursive_doubling(inp, out, rank, size):
    """Recursive doubling AllGather (power-of-two ranks only).

    log2(P) steps. At step k (k = 1, 2, 4, ...) rank r swaps the k contiguous
    blocks it already holds with rank r XOR k, doubling what it holds.
    """
    assert _is_pow2(size), "recursive doubling needs a power-of-two rank count"
    n = inp.numel()
    out[rank * n:(rank + 1) * n].copy_(inp)
    k = 1
    while k < size:
        peer = rank ^ k
        mine = (rank // k) * k              # first block of the group we hold
        theirs = (peer // k) * k            # first block of the group peer holds
        sreq = dist.isend(out[mine * n:(mine + k) * n], peer)
        rreq = dist.irecv(out[theirs * n:(theirs + k) * n], peer)
        sreq.wait()
        rreq.wait()
        k <<= 1


def _swing_peer(rank, step, size):
    """Swing peer: rank + rho(step) if rank is even, rank - rho(step) if odd (mod P),
    where rho(s) = sum_{i=0..s} (-2)^i = 1, -1, 3, -5, 11, ..."""
    rho = (1 - (-2) ** (step + 1)) // 3
    return (rank + rho) % size if rank % 2 == 0 else (rank - rho) % size


_swing_cache = {}


def _swing_schedule(size):
    """held[s][r] = set of blocks rank r holds before step s. Every rank computes the same
    table locally, so no extra communication is needed to know what the peer sends."""
    if size not in _swing_cache:
        held = [[{r} for r in range(size)]]
        for s in range(size.bit_length() - 1):
            cur, nxt = held[-1], []
            for r in range(size):
                p = _swing_peer(r, s, size)
                assert _swing_peer(p, s, size) == r      # peers are symmetric
                assert not (cur[r] & cur[p])             # nothing is sent twice
                nxt.append(cur[r] | cur[p])
            held.append(nxt)
        assert all(len(x) == size for x in held[-1])     # everyone ends with everything
        _swing_cache[size] = held
    return _swing_cache[size]


def allgather_swing(inp, out, rank, size):
    """Swing AllGather (power-of-two ranks only).

    Like recursive doubling, log2(P) steps in which a rank swaps everything it holds with
    one peer, but the peer alternates direction (+1, -1, +3, -5, ...) so exchanges stay
    between nearby ranks on a ring. The blocks held are not contiguous, so they are packed
    into a staging buffer before sending and unpacked after receiving.
    """
    assert _is_pow2(size), "swing needs a power-of-two rank count"
    held = _swing_schedule(size)
    n = inp.numel()
    out[rank * n:(rank + 1) * n].copy_(inp)
    view = out.view(size, n)
    for s in range(len(held) - 1):
        peer = _swing_peer(rank, s, size)
        mine, theirs = sorted(held[s][rank]), sorted(held[s][peer])
        sbuf = view[mine].contiguous()
        rbuf = torch.empty(len(theirs), n, dtype=out.dtype)
        sreq = dist.isend(sbuf, peer)
        rreq = dist.irecv(rbuf, peer)
        sreq.wait()
        rreq.wait()
        view[theirs] = rbuf


def broadcast_binary_tree(buf, rank, size, root=0):
    """Binary tree Broadcast. Ranks are renumbered relative to the root; node i has children
    2i+1 and 2i+2. Each non-root receives from its parent, then sends to its children."""
    rel = (rank - root) % size
    if rel != 0:
        dist.irecv(buf, ((rel - 1) // 2 + root) % size).wait()
    reqs = [dist.isend(buf, (c + root) % size) for c in (2 * rel + 1, 2 * rel + 2) if c < size]
    for r in reqs:
        r.wait()


def broadcast_binomial_tree(buf, rank, size, root=0):
    """Binomial tree Broadcast: ceil(log2 P) rounds; in each round every rank that already
    has the data sends it to a rank 2^k further along (relative to the root)."""
    rel = (rank - root) % size
    mask = 1
    while mask < size:                       # receive in the round given by our lowest set bit
        if rel & mask:
            dist.irecv(buf, ((rel - mask) + root) % size).wait()
            break
        mask <<= 1
    mask >>= 1
    reqs = []
    while mask > 0:                          # then forward to our subtree, largest hop first
        if rel + mask < size:
            reqs.append(dist.isend(buf, ((rel + mask) + root) % size))
        mask >>= 1
    for r in reqs:
        r.wait()


ALLGATHER = {"ring": allgather_ring, "recdbl": allgather_recursive_doubling, "swing": allgather_swing}
BROADCAST = {"binary": broadcast_binary_tree, "binomial": broadcast_binomial_tree}
