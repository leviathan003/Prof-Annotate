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
| stats label rescan | up to 1.5: the stats panel's full label re-read, which a debounce timer fired 5 s after the open (and after every burst of saves) |
| class counts | from 2.1: time from the start of the open until the per-class counts are complete. Only labels whose classes are unknown are read, once; saves never trigger a re-read |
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

### Step 2.1 (explorer and stats): what changed

Same machine and datasets, HEAD `b3d8644` against this change, run back to
back (this change twice, to show the spread).

| | 10k before | 10k after (2 runs) | 100k before | 100k after (2 runs) |
|---|---:|---:|---:|---:|
| open: first image (ms) | 814 | 644 / 710 | 5,518 | 3,146 / 3,891 |
| open: index complete (ms) | 450 | 463 / 537 | 5,513 | 3,209 / 3,970 |
| reopen: first image (ms) | 114 | 210 / 251 | 1,034 | 1,005 / 1,201 |
| reopen: index complete (ms) | 220 | 235 / 417 | 2,609 | 2,826 / 3,070 |
| stats label rescan, old (ms) | 240 | – | 1,997 | – |
| class counts complete, from open start (ms) | – | 847 / 925 | – | 5,748 / 7,621 |
| nav next, train end (ms) | 0.01 | 0.26 / 0.26 | 0.01 | 0.29 / 0.37 |
| explorer click, train end (ms) | 0.01 | 0.26 / 0.26 | 0.01 | 0.31 / 0.36 |
| prefetch hit display (ms) | 1.1 | 1.7 / 2.0 | 1.0 | 1.7 / 2.4 |
| jump (miss) display (ms) | 5.1 | 16.4 / 19.7 | 4.6 | 18.2 / 20.0 |
| peak RSS (MB) | 188 | 190 / 188 | 418 | 394 / 391 |

- **First open at 100k is about 2 s faster.** The loader hands the GUI thread
  fresh chunks and the explorer inserts their rows. Before, the explorer
  rebuilt its whole model on every 2000-entry chunk.
- **The first image uses the dataset's keypoint count.** data.yaml is read
  before the first chunk. Before, the GUI read the index object the worker
  was still extending, so on large datasets the first image was parsed with
  the schema's 133 keypoints (the parser logged "kpt count 19 in file does
  not match dataset default 133" in the before run, not in the after runs).
- **Class counts no longer re-read every label.** The old panel read every
  label file once on open and again 5 s after the stream and after every
  burst of saves. The index now keeps each image's histogram: images without
  a label are never opened, the rest are read once, and a save updates the
  counts directly.
- **Cost: about 0.3 ms per step and about 15 ms on a jump.** Every step now
  selects the image's row in the explorer and scrolls to it. Selecting is
  0.25-0.5 ms; repainting the QSS-styled tree viewport is about 6 ms
  (offscreen), and on a jump that repaint runs before the decoded image is
  shown. Both are far under the targets (5 ms bookkeeping, 50 ms display).

### Still open (week 2)

- **Open at 100k: 5 s to the first image**, and the first open writes about
  40k empty label files (2.1: lazy labels, sqlite index cache).
- **Class counts on reopen** still read every label once (2.5-3 s of
  background work at 100k); the sqlite index cache (2.1) will store the
  histograms.
- **Explorer repaint** costs about 6 ms per navigation step because of QSS
  `::item` styling; a painting delegate in the 4.1 visual revamp should cut it.
- **Prefetch stops at 80% of the cache budget.** With full-HD frames
  (6.2 MB decoded) the cache passes 80% after about 33 images and prefetch
  never runs again: hit rate 0 and 1 of 8 window fills (2.2: window-aware
  eviction).
