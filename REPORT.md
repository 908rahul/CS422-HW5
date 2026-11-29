# Assignment 5: Collective Communication

CS 422: Computer Networks, Fall 2026

Group: Rahul Siddharth, Vraj Patel, Jay Sunkara, Priyanka Soe

# Part 1: Setup and Ring AllGather

Repo: https://github.com/908rahul/CS422-HW5

Code links (pinned to commit 82dda04):

- Ring AllGather, `allgather_ring`: [collectives.py L5-L24](https://github.com/908rahul/CS422-HW5/blob/82dda041076c24a5050684c4f45e788297199592/collectives.py#L5-L24)
- Process-group setup: [test_ring.py L13-L17](https://github.com/908rahul/CS422-HW5/blob/82dda041076c24a5050684c4f45e788297199592/test_ring.py#L13-L17)
- Correctness test: [test_ring.py L18-L24](https://github.com/908rahul/CS422-HW5/blob/82dda041076c24a5050684c4f45e788297199592/test_ring.py#L18-L24)
- Timing: [test_ring.py L25-L37](https://github.com/908rahul/CS422-HW5/blob/82dda041076c24a5050684c4f45e788297199592/test_ring.py#L25-L37)

## 1. Setup
Each experiment launches P processes on one machine with `torch.multiprocessing.spawn`.
Each process calls `dist.init_process_group("gloo")` (rank 0 at 127.0.0.1) and
communicates only via `dist.isend`, `dist.irecv` and `.wait()`. Each process uses one
thread. Data is `float32`. **Message size** for AllGather means the size of each rank's
own block; the output buffer is P times larger.

## 2. Ring AllGather
Ranks form a ring. Rank r starts with block r. In each of the P−1 steps, rank r sends the
block it received last step (initially its own) to rank (r+1) mod P and receives a new
block from rank (r−1) mod P. At step s it sends block (r−s) mod P and receives block
(r−s−1) mod P. Both the `isend` and `irecv` are posted before either is waited on, so
the ring cannot deadlock. After P−1 steps every rank holds all P blocks.

Cost model: P−1 steps, each moving one block, so time ≈ (P−1)·(α + n·β), i.e. linear
in P and in n.

## 3. Correctness testing
Rank i fills its block with the value i. After the call, every rank's output must equal
`[0…0, 1…1, …, P−1…P−1]`. We checked this on every rank for P = 2…8 (including
non-power-of-two P) and block sizes 4 B, 1 KB, 64 KB and 1 MB. **All configurations
passed.**

## 4. Timing (ring only; completion time = slowest rank, median of 10 runs after 2 warm-ups)

| ranks | 1 KB (ms) | 64 KB (ms) | 1 MB (ms) | 16 MB (ms) |
|---|---|---|---|---|
| 2 | 0.207 | 0.366 | 1.308 | 25.015 |
| 3 | 0.635 | 0.489 | 2.624 | 63.886 |
| 4 | 0.552 | 0.890 | 5.762 | 133.425 |
| 5 | 1.037 | 1.503 | 9.812 | 227.159 |
| 6 | 1.429 | 2.246 | 14.161 | 327.339 |
| 7 | 1.866 | 3.137 | 19.751 | 460.892 |
| 8 | 2.478 | 4.235 | 27.122 | 616.498 |

**Observations.** For large blocks, time increases steadily with the number of ranks and
with block size, as the (P−1)-step model predicts. It grows faster than the model says,
though: at 16 MB, 2→8 ranks takes 25 ms → 616 ms (about 25×) while the step count only
grows 7× (1 to 7). We suspect shared-machine contention (not tested; see below). Small blocks are dominated by
per-step latency. Caveat: all ranks share one machine over loopback, so contention for
CPU and memory bandwidth inflates the large-message times as P grows; these numbers show
trends, not real network behaviour.

Reproduce: `python3 test_ring.py`

---

# Part 2: Remaining AllGather algorithms, Broadcast, and experiments

Code: `collectives.py` (all algorithms), `test_collectives.py` (correctness),
`benchmark.py` (experiments → `results.csv`), `plot.py` (figures).

Code links (pinned to commit bebe628):

- Recursive doubling AllGather, `allgather_recursive_doubling`: [collectives.py L32-L50](https://github.com/908rahul/CS422-HW5/blob/bebe628a36de2bb2e808b88c6bf1b4f07b4fde35/collectives.py#L32-L50)
- Swing AllGather (peer function, schedule, `allgather_swing`): [collectives.py L53-L103](https://github.com/908rahul/CS422-HW5/blob/bebe628a36de2bb2e808b88c6bf1b4f07b4fde35/collectives.py#L53-L103)
- Binary tree Broadcast, `broadcast_binary_tree`: [collectives.py L106-L114](https://github.com/908rahul/CS422-HW5/blob/bebe628a36de2bb2e808b88c6bf1b4f07b4fde35/collectives.py#L106-L114)
- Binomial tree Broadcast, `broadcast_binomial_tree`: [collectives.py L117-L134](https://github.com/908rahul/CS422-HW5/blob/bebe628a36de2bb2e808b88c6bf1b4f07b4fde35/collectives.py#L117-L134)
- Correctness tests: [test_collectives.py L13-L56](https://github.com/908rahul/CS422-HW5/blob/bebe628a36de2bb2e808b88c6bf1b4f07b4fde35/test_collectives.py#L13-L56)
- Benchmark: [benchmark.py L17-L69](https://github.com/908rahul/CS422-HW5/blob/bebe628a36de2bb2e808b88c6bf1b4f07b4fde35/benchmark.py#L17-L69)
- Plots: [plot.py L1-L30](https://github.com/908rahul/CS422-HW5/blob/bebe628a36de2bb2e808b88c6bf1b4f07b4fde35/plot.py#L1-L30)

(Ring AllGather and its test are linked in Part 1; they are in the same files at an earlier commit.)

## 5. Algorithms

**AllGather, recursive doubling** (`allgather_recursive_doubling`; power-of-two ranks).
log2(P) steps. At step k = 1, 2, 4, … rank r exchanges the k contiguous blocks it holds with
rank r XOR k, so the data it holds doubles each step.

**AllGather, Swing** (`allgather_swing`; power-of-two ranks). Also log2(P) steps, but the
peer at step s is r + ρ(s) for even r and r − ρ(s) for odd r (mod P), with
ρ(s) = (−2)^0 + (−2)^1 + … + (−2)^s = 1, −1, 3, −5, 11, …. Peers therefore alternate direction and stay
close on a ring. Each rank computes locally (identically on all ranks) which blocks every rank
holds before each step, and asserts that peers are symmetric and that exchanges never overlap.
The blocks held are not contiguous, so they are packed into a staging buffer before sending
and unpacked after receiving.

**Broadcast, binary tree** (`broadcast_binary_tree`). Ranks are renumbered relative to the
root; node i has children 2i+1 and 2i+2. Each rank receives from its parent, then sends to
its children with two `isend`s.

**Broadcast, binomial tree** (`broadcast_binomial_tree`). ceil(log2 P) rounds; each rank
receives in the round given by its lowest set bit (relative rank), then forwards to relative
ranks +2^k for decreasing k. Works for any P and any root.

## 6. Correctness testing (`python3 test_collectives.py`)
Every algorithm is checked on every rank. AllGather: rank i contributes its id; output must be
`[0…0, 1…1, …]`. Broadcast: the root holds 7.0, everyone else −1.0; all must end with 7.0.
Configurations: P = 2…8 and 16 (ring and both broadcasts for all P; recursive doubling and
Swing for P = 2, 4, 8, 16), block sizes 4 B, 1 KB, 64 KB, 1 MB, and broadcast roots 0, P/2
and P−1. **All passed.**

## 7. Experiments (`python3 benchmark.py`, `python3 plot.py`)
Same setup as Part 1 (single machine with 12 cores, loopback, gloo, one thread per process).
Each point is the slowest rank's time for one call, median of 10 runs after 2 warm-ups.
Sweep 1: message size 1 KB → 16 MB at 8 ranks. Sweep 2: 2, 4, 8, 16 ranks at 1 MB. The size
is capped at 16 MB because AllGather output buffers are P times larger. 16 ranks is more than
the 12 cores, so those points are oversubscribed. For AllGather, message size is the
per-rank block.

![AllGather vs message size](allgather_vs_size.png)
![AllGather vs ranks](allgather_vs_ranks.png)
![Broadcast vs message size](broadcast_vs_size.png)
![Broadcast vs ranks](broadcast_vs_ranks.png)

AllGather, 8 ranks, completion time (ms):

| block | Ring | Rec. doubling | Swing |
|---|---|---|---|
| 1 KB | 2.596 | 1.014 | 1.051 |
| 16 KB | 2.837 | 1.423 | 1.431 |
| 256 KB | 8.932 | 7.510 | 7.921 |
| 1 MB | 26.683 | 30.516 | 29.532 |
| 4 MB | 102.046 | 143.966 | 148.004 |
| 16 MB | 616.157 | 707.838 | 715.390 |

AllGather, 1 MB, vs ranks (ms): ring 2.24 / 5.75 / 26.7 / 121.5, rec. doubling 1.29 / 6.51 /
30.5 / 138.9, Swing 1.39 / 7.02 / 29.5 / 140.9, for P = 2 / 4 / 8 / 16.

Broadcast, 8 ranks (ms): binary / binomial = 0.429 / 0.391 (1 KB), 1.249 / 1.186 (256 KB),
3.565 / 3.452 (1 MB), 77.4 / 73.2 (16 MB). Broadcast, 1 MB vs ranks, P = 2 / 4 / 8 / 16:
binary 0.73 / 1.83 / 3.57 / 7.31, binomial 0.71 / 1.66 / 3.45 / 7.47.

## 8. Analysis
* **Small messages favour log-step algorithms.** At 1 KB and 8 ranks, recursive doubling and
  Swing (3 steps) take about 1.0 ms versus 2.6 ms for ring (7 steps), roughly 2.5× faster,
  matching the step-count difference when latency dominates.
* **Large messages favour ring here.** Above about 1 MB per rank the order flips and ring is
  fastest (16 MB: 616 ms vs 708 / 715 ms). In theory all three move the same total volume per
  rank, (P−1)·n, so we expected a tie, not a ring win. We did not isolate the cause; a
  plausible guess is that ring only ever has one block in flight per link while the others
  send much larger messages at once, which stresses shared memory bandwidth on one machine.
  Swing additionally pays for packing and unpacking.
* **Swing ≈ recursive doubling.** Swing's benefit is shorter distances on a ring or torus
  network. Loopback has no topology, so there is nothing to gain and the extra packing cost
  slightly hurts. This experiment therefore cannot show Swing's intended advantage.
* **Scaling with ranks.** At 1 MB, once P ≥ 4, AllGather time grows about 4.5× per doubling of ranks
  for all three algorithms (2→4 is smaller, 2.6–5×). Total data moved grows as P(P−1), about 4× per doubling, so
  this looks bandwidth-bound on the machine's shared memory, not network-latency-bound.
  The 16-rank points are also oversubscribed (12 cores).
* **Broadcast: the two trees are very close.** Binomial is slightly faster in most points
  (up to about 10%), but binary is slightly ahead at 16 ranks, 1 MB (7.31 vs 7.47 ms). With
  differences this small and a single run per point we do not claim a winner. Time grows
  roughly linearly with ranks (about 2× per doubling, 0.7 → 7.3 ms from 2 → 16 ranks), not
  logarithmically. We believe this is because every rank's copy comes out of one machine's
  memory bandwidth, so total traffic (P−1)·n dominates tree depth. We did not test this.
* **Limitations.** All results are from one machine over loopback with a single run
  per point, so absolute times and the ring/rec. doubling crossover depend on this machine
  and show trends, not real network behaviour.
