# Benchmarks

`scripts/bench_index.py` measures indexing, navigation and image prefetch on a
synthetic structured dataset. It generates the dataset once (tiny JPEGs, 19
keypoint labels on about 60% of the images, 10% in val) and reuses it.

```bash
python scripts/bench_index.py                                   # 10k and 100k images, 64x48
python scripts/bench_index.py --sizes 2000 --image-size 1920x1080   # realistic decode cost
python scripts/bench_index.py --json results.json
pytest -m bench                                                 # asserts the targets reached so far
```

The app runs offscreen with a throwaway HOME, so real settings and sessions are
never touched. Label files the app creates during an open are deleted again,
so every run starts from the same state.

## What the numbers mean

| Row | Measures |
|---|---|
| index | `load_dataset` / `stream_dataset` in-process (median of 3), and the Python heap the index holds |
| open | `MainWindow` open of a never-opened dataset: first image on screen, index complete, label files created on the way |
| reopen | the same dataset opened again in the same session |
| stats label rescan | the stats panel's full label re-read, which a debounce timer fires 5 s after the open |
| nav | one arrow-key step (`next`, `prev`) or explorer click (`select`), with image loading and prefetch stubbed out, at four positions in the dataset. A cost that grows with position is an O(N) scan |
| prefetch | real canvas. Hit: step to an image that is already decoded. Next-not-ready: the step waited 3 s and the image was still not prefetched. Jump: open an image far from the current one. Window fill: time until the ±10 neighbours are decoded |
| memory | RSS after open and at the end, peak RSS, decoded-image cache use / budget |

Targets (plan 2.2, at 100k): warm open < 1.5 s, cold index < 10 s, nav-step
bookkeeping < 5 ms, display on a prefetch hit < 50 ms, steady-state memory
within budget.

## Results

Machine: Intel Core i5-14450HX (16 threads), Linux 7.2, Python 3.12, datasets
on tmpfs, Qt offscreen (decoded-image cache budget 256 MB). Medians. "Before"
is the app code at `448aa85`; "after" is plan step 1.5 (O(1) index lookups).

The open and reopen rows vary by ±50% between runs: a second baseline run
measured a 100k reopen at 5.2 s against 1.7 s here. Compare them only across
large changes. The nav rows and the index heap are stable.

| | 10k before | 10k after | 100k before | 100k after | 2k HD before | 2k HD after |
|---|---:|---:|---:|---:|---:|---:|
| load_dataset (ms) | 42 | 48 | 418 | 557 | 11 | 12 |
| stream_dataset total (ms) | 39 | 52 | 436 | 484 | 12 | 8 |
| index heap (MB) | 4.5 | 5.4 | 45.5 | 56.0 | 0.9 | 1.1 |
| open: first image (ms) | 825 | 902 | 5,063 | 5,324 | 537 | 506 |
| open: index complete (ms) | 561 | 566 | 5,060 | 5,306 | 346 | 319 |
| open: label files created | 3,928 | 3,928 | 39,895 | 39,895 | 817 | 817 |
| reopen: first image (ms) | 119 | 120 | 995 | 1,056 | 75 | 40 |
| reopen: index complete (ms) | 266 | 253 | 1,651 | 2,494 | 80 | 45 |
| stats label rescan (ms) | 320 | 265 | 1,989 | 1,887 | 86 | 70 |
| nav next, train start (ms) | 0.03 | 0.02 | 0.03 | 0.02 | 0.02 | 0.02 |
| nav next, train middle (ms) | 2.49 | 0.01 | 28.09 | 0.01 | 1.10 | 0.02 |
| nav next, train end (ms) | 5.18 | 0.01 | 48.73 | 0.01 | 1.47 | 0.02 |
| nav next, val end (ms) | 2.11 | 0.01 | 20.78 | 0.01 | 0.61 | 0.02 |
| explorer click, train end (ms) | 3.36 | 0.01 | 32.41 | 0.01 | 0.95 | 0.01 |
| prefetch hit display (ms) | 2.9 | 1.2 | 21.2 | 1.3 | – | – |
| prefetch hit rate | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 | 0.00 |
| jump (miss) display (ms) | 8.4 | 4.8 | 51.0 | 4.8 | 20.5 | 21.3 |
| window fill (ms) | 23 | 21 | 94 | 29 | 198 | 236 |
| window fills completed | 8/8 | 8/8 | 8/8 | 8/8 | 1/8 | 1/8 |
| RSS after open (MB) | 172 | 176 | 328 | 352 | 342 | 343 |
| peak RSS (MB) | 191 | 195 | 371 | 425 | 504 | 514 |
| decoded cache used / budget (MB) | 2 / 256 | 2 / 256 | 2 / 256 | 2 / 256 | 255 / 256 | 255 / 256 |

### Step 1.5: what changed

- **Navigation is O(1).** An arrow-key step or explorer click costs about
  0.01 ms anywhere in the dataset. Before, it grew with position, to 49 ms
  per step near the end of 100k images (three `list.index()` scans per step).
- At 100k, displaying an already-prefetched image fell from 21 ms to 1.3 ms
  and a jump from 51 ms to 4.8 ms, since both included those scans.
- Cost: the index holds 10.5 MB more per 100k images (the path map and two
  position fields per entry). `load_dataset` is within noise of before
  (interleaved A/B runs at 100k: 499-554 ms after, 487-533 ms before).

### Still open (week 2)

- **Open at 100k: 5 s to the first image**, and the first open writes about
  40k empty label files (2.1: lazy labels, sqlite index cache).
- **Stats rescan:** the stats panel re-reads every label (about 2 s at 100k)
  5 s after every open and every burst of saves (2.1: index cache).
- **Prefetch stops at 80% of the cache budget.** With full-HD frames
  (6.2 MB decoded) the cache passes 80% after about 33 images and prefetch
  never runs again: hit rate 0 and 1 of 8 window fills (2.2: window-aware
  eviction).
