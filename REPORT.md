# Assignment 5: Collective Communication

CS 422: Computer Networks, Fall 2026

Group: Rahul Siddharth, Vraj Patel, Jay Sunkara, Priyanka Soe

Repo: [https://github.com/908rahul/CS422-HW5](https://github.com/908rahul/CS422-HW5)

## 1. Overview and code links

We implemented three AllGather algorithms (ring, recursive doubling, Swing) and two Broadcast
algorithms (binary tree, binomial tree) using the PyTorch gloo backend with only `isend`,
`irecv` and `wait`. We tested them for correctness and measured completion time across message
sizes and numbers of ranks. All links below point to commit bebe628.

- Ring AllGather, `allgather_ring`: [collectives.py L6-L25](https://github.com/908rahul/CS422-HW5/blob/bebe628a36de2bb2e808b88c6bf1b4f07b4fde35/collectives.py#L6-L25)
- Recursive doubling AllGather, `allgather_recursive_doubling`: [collectives.py L32-L50](https://github.com/908rahul/CS422-HW5/blob/bebe628a36de2bb2e808b88c6bf1b4f07b4fde35/collectives.py#L32-L50)
- Swing AllGather (peer function, schedule, `allgather_swing`): [collectives.py L53-L103](https://github.com/908rahul/CS422-HW5/blob/bebe628a36de2bb2e808b88c6bf1b4f07b4fde35/collectives.py#L53-L103)
- Binary tree Broadcast, `broadcast_binary_tree`: [collectives.py L106-L114](https://github.com/908rahul/CS422-HW5/blob/bebe628a36de2bb2e808b88c6bf1b4f07b4fde35/collectives.py#L106-L114)
- Binomial tree Broadcast, `broadcast_binomial_tree`: [collectives.py L117-L134](https://github.com/908rahul/CS422-HW5/blob/bebe628a36de2bb2e808b88c6bf1b4f07b4fde35/collectives.py#L117-L134)
- Correctness tests: [test_collectives.py L13-L56](https://github.com/908rahul/CS422-HW5/blob/bebe628a36de2bb2e808b88c6bf1b4f07b4fde35/test_collectives.py#L13-L56)
- Benchmark: [benchmark.py L17-L69](https://github.com/908rahul/CS422-HW5/blob/bebe628a36de2bb2e808b88c6bf1b4f07b4fde35/benchmark.py#L17-L69)
- Plots: [plot.py L1-L30](https://github.com/908rahul/CS422-HW5/blob/bebe628a36de2bb2e808b88c6bf1b4f07b4fde35/plot.py#L1-L30)

## 2. Setup and methodology

Each experiment launches P processes on one machine (12 cores) with
`torch.multiprocessing.spawn`. Each process calls `dist.init_process_group("gloo")` (rank 0 at
127.0.0.1) and communicates only via `dist.isend`, `dist.irecv` and `.wait()`. Each process uses
one thread and the data is `float32`. For AllGather, **message size** is the size of each rank's
own block; the output buffer is P times larger. For Broadcast it is the size of the broadcast
buffer.

Each data point is the slowest rank's time for one call, taken as the median of 10 runs after 2
warm-ups, with a barrier before every run. Sweep 1 varies message size from 1 KB to 16 MB at 8
ranks. Sweep 2 uses 2, 4, 8 and 16 ranks at a fixed 1 MB message. The message size is capped at
16 MB because AllGather output buffers are P times larger. 16 ranks is more than the 12 cores, so
those points are oversubscribed. Commands: `python3 test_collectives.py`,
`python3 benchmark.py`, `python3 plot.py`.

## 3. AllGather algorithms

**Ring** (`allgather_ring`; any number of ranks). P−1 steps. At step s, rank r sends block
(r−s) mod P to rank (r+1) mod P and receives block (r−s−1) mod P from rank (r−1) mod P. Both the
`isend` and `irecv` are posted before either is waited on, so the ring cannot deadlock. Cost is
about (P−1)·(α + n·β).

**Recursive doubling** (`allgather_recursive_doubling`; power-of-two ranks). log2(P) steps. At
step k = 1, 2, 4, … rank r exchanges the k contiguous blocks it holds with rank r XOR k, so the
data it holds doubles each step.

**Swing** (`allgather_swing`; power-of-two ranks). Also log2(P) steps, but the peer at step s is
r + ρ(s) for even r and r − ρ(s) for odd r (mod P), with
ρ(s) = (−2)^0 + (−2)^1 + … + (−2)^s = 1, −1, 3, −5, 11, …. Peers therefore alternate direction
and stay close on a ring. Each rank computes locally (identically on all ranks) which blocks every
rank holds before each step, and asserts that peers are symmetric and that exchanges never
overlap. The blocks held are not contiguous, so they are packed into a staging buffer before
sending and unpacked after receiving.

## 4. Broadcast algorithms

**Binary tree** (`broadcast_binary_tree`; any number of ranks, any root). Ranks are renumbered
relative to the root; node i has children 2i+1 and 2i+2. Each rank receives from its parent,
then sends to its children with two `isend`s.

**Binomial tree** (`broadcast_binomial_tree`; any number of ranks, any root). ceil(log2 P)
rounds. Each rank receives in the round given by its lowest set bit (relative rank), then
forwards to relative ranks +2^k for decreasing k.

## 5. Correctness testing

Every algorithm is checked on every rank (`python3 test_collectives.py`). AllGather: rank i
contributes its id, and the output must be `[0…0, 1…1, …]`. Broadcast: the root holds 7.0 and
everyone else −1.0; all must end with 7.0. Configurations: P = 2…8 and 16 (ring and both
broadcasts for all P; recursive doubling and Swing for P = 2, 4, 8, 16), block sizes 4 B, 1 KB,
64 KB and 1 MB, and broadcast roots 0, P/2 and P−1. **All tests passed.**

## 6. Results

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

## 7. Analysis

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
* **Scaling with ranks.** At 1 MB, once P ≥ 4, AllGather time grows about 4.5× per doubling of
  ranks for all three algorithms (2→4 is smaller, 2.6–5×). Total data moved grows as P(P−1),
  about 4× per doubling, so this looks bandwidth-bound on the machine's shared memory, not
  network-latency-bound. The 16-rank points are also oversubscribed (12 cores).
* **Broadcast: the two trees are very close.** Binomial is slightly faster in most points (up
  to about 10%), but binary is slightly ahead at 16 ranks, 1 MB (7.31 vs 7.47 ms). With
  differences this small and a single run per point we do not claim a winner. Time grows
  roughly linearly with ranks (about 2× per doubling, 0.7 → 7.3 ms from 2 → 16 ranks), not
  logarithmically. We believe this is because every rank's copy comes out of one machine's
  memory bandwidth, so total traffic (P−1)·n dominates tree depth. We did not test this.
* **Limitations.** All results are from one machine over loopback with a single run per
  point, so absolute times and the ring/rec. doubling crossover depend on this machine and
  show trends, not real network behaviour.
