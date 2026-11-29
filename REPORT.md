# Assignment 5: Collective Communication — Part 1: Setup and Ring AllGather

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
