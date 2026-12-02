# Benchmarks

`tools/bench_index.py` measures indexing, navigation and image prefetch on a
synthetic structured dataset. It generates the dataset once (tiny JPEGs, 19
keypoint labels on about 60% of the images, 10% in val) and reuses it.

```bash
python tools/bench_index.py                                   # 10k and 100k images, 64x48
python tools/bench_index.py --sizes 2000 --image-size 1920x1080   # realistic decode cost
python tools/bench_index.py --json results.json
pytest -m bench                                                 # asserts the targets reached so far
```

The app runs offscreen with a throwaway HOME, so real settings, sessions and
the index cache are never touched, and every run starts with an empty index
cache. Before 2.1 an open created empty label files; the benchmark deletes them
again, so every run starts from the same state.

## What the numbers mean

| Row | Measures |
|---|---|
| index | `load_dataset` / `stream_dataset` in-process (median of 3), and the Python heap the index holds |
| open | `MainWindow` open of a never-opened dataset (from 2.1: no index cache yet): first image on screen, index complete, label files created on the way |
| reopen | the same dataset opened again in the same session (from 2.1: with the index cache the first open wrote) |
| stats label rescan | up to 1.5: the stats panel's full label re-read, which a debounce timer fired 5 s after the open (and after every burst of saves) |
| class counts | from 2.1: time from the start of the open until the per-class counts are complete. Only labels whose classes are unknown are read, once; saves never trigger a re-read |
| nav | one arrow-key step (`next`, `prev`) or explorer click (`select`), with image loading and prefetch stubbed out, at four positions in the dataset. A cost that grows with position is an O(N) scan |
| prefetch | real canvas. Hit: step to an image that is already decoded. Next-not-ready: the step waited 3 s and the image was still not prefetched. Jump: open an image far from the current one. Window fill: time until the neighbours the app planned are decoded (±10 before 2.2; since 2.2 the prefetcher's own window, 12 by default) |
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

### Step 2.1 (lazy labels, index cache, explorer filter): what changed

Same machine, 64x48 datasets on tmpfs. HEAD `5349214` three times against
this change twice; ranges are the spread over the runs.

| | 10k before | 10k after | 100k before | 100k after |
|---|---:|---:|---:|---:|
| open: first image (ms) | 657-771 | 797-809 | 2,753-3,067 | 1,468-1,475 |
| open: index complete (ms) | 497-753 | 352-366 | 2,802-3,118 | 1,536-1,562 |
| open: label files created | 3,928 | 0 | 39,895 | 0 |
| open: class counts complete (ms) | 846-1,093 | 843-861 | 5,070-5,634 | 5,031-5,199 |
| reopen: first image (ms) | 227-237 | 127-144 | 952-1,155 | 889-913 |
| reopen: index complete (ms) | 380-488 | 152-173 | 2,577-2,942 | 1,986-2,006 |
| reopen: class counts complete (ms) | 718-818 | 294-310 | 4,832-5,390 | 2,701-2,834 |
| reopen: labels read | 6,072 | 0 | 60,105 | 0 |
| load_dataset, uncached (ms) | 45-57 | 60-73 | 508-580 | 722-749 |
| nav next, train end (ms) | 0.27-0.29 | 0.33 | 0.17-0.18 | 0.14-0.20 |
| prefetch hit display (ms) | 1.6-2.0 | 1.6-1.9 | 1.5-1.6 | 1.5-1.6 |
| peak RSS (MB) | 188-193 | 185-187 | 391-397 | 417 |

- **First open at 100k is about 1.4 s faster to the first image and creates
  no files.** Labels are written on first save; `Ctrl+Shift+M` makes the
  empty ones on request.
- **A reopen reads no labels.** The index cache (one sqlite file per dataset
  under the user cache directory) keeps each images folder's listing with its
  mtime, and each label's size, mtime and class histogram. Label folders are
  still listed and stat-ed on every open, because a label rewritten in place
  doesn't change its folder's mtime; only changed labels are read.
- **The tree no longer calls back into Python for every row's children.**
  Profiling the GUI thread during a 100k open showed the tree view calling
  the model's `flags()` 384k times (each one rebuilding a Qt enum OR),
  `index()` 192k times (each going through `hasIndex`, which calls Python
  twice more) and `rowCount()` 384k times. Flags are now built once, image
  rows carry `ItemNeverHasChildren` and `index()` checks its own bounds.
- **Class histograms are read after the index is in the GUI.** Reading 60k
  labels in Python on the loader thread competed for the GIL with the GUI
  thread working through the queued chunks.
- **A reload waits for the previous load's cache save.** Reopening the same
  dataset while the last load was still writing its cache read every label
  again (the benchmark's reopen hit this).
- Cost: the uncached in-process `load_dataset` is about 200 ms slower at 100k,
  because it now stats every label the way the cache needs (the GUI always
  goes through the cache). The scan holds about 20 MB more at its peak (the
  label rows it saves).

### Steps 2.2-2.4 (prefetcher, controllers, settings): what changed

Same machine, 64x48 datasets on tmpfs, two runs of this change. "Before" is
step 2.1 (`20601d5`, its own ranges from the table above); full-HD rows are
2,000 1920x1080 images, before from the 1.5 table.

| | 10k before | 10k after | 100k before | 100k after | 2k HD before | 2k HD after |
|---|---:|---:|---:|---:|---:|---:|
| open: first image (ms) | 797-809 | 212 / 222 | 1,468-1,475 | 715 / 726 | 506 | 522 |
| open: index complete (ms) | 352-366 | 365 / 383 | 1,536-1,562 | 1,220 / 1,223 | 319 | 457 |
| reopen: first image (ms) | 127-144 | 100 / 102 | 889-913 | 668 / 721 | 40 | 82 |
| reopen: index complete (ms) | 152-173 | 159 / 170 | 1,986-2,006 | 1,463 / 1,361 | 45 | 88 |
| nav next, train end (ms) | 0.33 | 0.22 / 0.17 | 0.14-0.20 | 0.22 / 0.14 | 0.02 | 0.20 |
| prefetch hit display (ms) | 1.6-1.9 | 1.80 / 1.81 | 1.5-1.6 | 2.29 / 1.58 | – | 3.65 |
| prefetch hit rate | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 | 1.00 |
| jump (miss) display (ms) | – | 18.2 / 17.7 | – | 19.6 / 15.9 | 21.3 | 37.2 |
| window fill (ms, completed) | – | 23 (8/8) | – | 25 (8/8) | 236 (1/8) | 139 (8/8) |
| peak RSS (MB) | 185-187 | 183 / 180 | 417 | 415 / 415 | 514 | 558 |
| decoded cache used / budget (MB) | 2 / 256 | 2 / 256 | 2 / 256 | 2 / 256 | 255 / 256 | 253 / 256 |

Targets at 100k: warm open (reopen to index complete) 1.36-1.46 s < 1.5 s;
cold index 1.2 s < 10 s; nav-step bookkeeping 0.14-0.22 ms < 5 ms; display on
a prefetch hit 1.6-2.3 ms < 50 ms; decoded frames stay within the budget
(full HD: 253 of 256 MB).

- **Prefetch works with large images.** The old cache stopped prefetching at
  80% of its budget, so with full-HD frames it never prefetched again after
  about 33 images (hit rate 0). The ImagePrefetcher evicts frames outside the
  window first, then the window's farthest neighbour, and shrinks the window
  to what the budget holds at the running average frame size.
- **One priority queue, cancelled on every move.** The foreground image is
  decoded first, then neighbours nearest first, travel side first; moving
  drops queued work that left the window. The queue is our own:
  `QThreadPool.tryTake` hands a cancelled runnable back to PySide, which
  never frees it (measured on PySide 6.12: every taken runnable stayed alive).
- **The window leans toward travel** (12 neighbours: 9 ahead, 3 behind;
  6 and 6 after a jump), set in Settings > Performance.
- **Decode and label parsing moved off the GUI thread.** Workers produce a
  QImage in the native 32-bit format (QPixmap.fromImage then copies without
  converting) and the parsed label, which carries the label file's size and
  mtime so a label written since is read again. The bench's 64x48 frames are
  too small to show the saving; the HD hit display stays at 3.7 ms.
- **The first image of a load shows sooner.** The loader waits after its
  first chunk until the GUI thread has shown it: that handler ran 5-10x slower
  while the loader held the GIL scanning (255 ms against 23 ms on a warm 100k
  reopen). Interleaved A/B over four reopens each: median first image 400-440
  ms with the wait, 590-635 ms without; index complete within noise.
- **Fewer, larger chunks after the first.** Scan steps are merged and handed
  over at most every 80 ms (5 chunks at 100k instead of 50). Each chunk cost
  the GUI thread a model insert and, under the expanded split, a tree
  relayout over every row so far.
- HD jump display rose from 21 to 37 ms: frames are decoded to 32-bit (8.3 MB
  instead of 6.2 MB per full-HD frame) and two workers decode at once. Still
  well under the 50 ms display target.

### 1.2.0: startup, memory and auto-annotation

**Startup** (`tools/bench_startup.py`: the real `app.main()` in fresh
processes, throwaway HOME, offscreen; medians, ms since the process started):

| milestone | before (503f1da) | 1.2.0 |
|---|---|---|
| splash on screen | 855 | 515–653 |
| window ready (sample dataset) | 2314 | 1162–1321 |
| first image (sample dataset) | 2490 | 1330–1519 |
| window ready (real 18,379-image dataset) | 2476 | 1313 |
| first image (real 18,379-image dataset)\* | 4488 | 3376 |

\* includes copying the dataset's 18k image links into the benchmark's
scratch folder, the same in both columns.

What changed:
- The splash shows right after the QApplication and theme, and the window is
  built behind it. It used to be built first, with a fixed 1.4 s splash
  after it. The splash now stays at least 600 ms and closes as soon as the
  window is ready. Pillow's plugins load behind the splash.
- Icons render lazily (a `QIconEngine` per icon: only the sizes, modes and
  states Qt asks for). It was 163 SVG renders when the window was built.
- onnxruntime and OpenCV still load only on the first auto-annotation.
- The packaged binary keeps its unpacked files (about 645 MB) in the user
  cache, one folder per build (`--onefile-tempdir-spec`), instead of writing
  them to a fresh temp folder and deleting them on every launch. Older builds'
  folders are pruned after start. This saves the writes, not the time: the
  onefile wrapper still takes about 1.8 s per launch to decompress and check
  its payload (`--version` through the wrapper: 1.8–2.0 s, cold or cached;
  the unpacked program itself: 55 ms). Installing the unpacked app instead of
  the single file would remove that wait; it is not done yet.

**Memory** (RSS, MB):

| state | before | 1.2.0 |
|---|---|---|
| window idle | 155 | 157 |
| an image on the canvas | 210 | 209 |
| model loaded after an auto-annotation | 418 (peak 432) | 414 (peak 431) |
| model released | 253 | 257 |

The model costs about 200 MB while loaded, so it now unloads after
**2 minutes** idle (was 5; Settings → Performance → Keep model loaded), and
when you switch datasets. The ~45 MB left after the release is the
onnxruntime and OpenCV libraries staying mapped. While idle, the only timer
running is the workshop's 180 ms animation, and none runs when the workshop
is folded or the window is minimised.

**Auto-annotation** (`tools/bench_inference.py`, 50 public val photos,
measured while the machine was also busy, so approximate):

| metric | before (auto threads) | 1.2.0 (auto threads) | before (4 cores) | 1.2.0 (4 cores) |
|---|---|---|---|---|
| bulk images/s | 1.888 | **2.123 (+12%)** | 1.10–1.15 | 1.08–1.16 |
| bulk ms/image | 530 | 471 | 870–905 | 863–922 |
| 2nd and later single auto-annotate (ms) | 848 | **544 (−36%)** | 1056–1213 | 839–866 |
| first single auto-annotate (ms) | 965 | 880 | 1164–1230 | 1207–1228 |
| postprocess, 1 / 10 / 40 people (ms) | 48 / 59 / 145 | 26 / 36 / 95 | 27 / 52 / 133 | 17 / 32 / 80 |
| peak RSS (MB) | 408 | 467 | 401–407 | 466–472 |

Outputs are bit-identical to the old code: 236 detections with masks on the
50 photos, plus synthetic tensors. Pinned to 4 cores, bulk throughput didn't
change: onnxruntime's threads already fill them, so overlapping decode and
postprocess has no spare CPU.

**Real dataset** (the 19-keypoint set, 18,379 public photos and 131k people;
`PROFANNOTATE_REAL_DATASET=… pytest tests/realdata`):
- Every label reads back identically after parse → write → parse.
- Stepping through 150 real photos: median step under 250 ms, each with its
  own label.
- The model finds people on every sampled photo, with a proposal centred on a
  labelled person on at least 90% of them. The labels' boxes hug the
  keypoints (+5 px) while the model boxes the whole person, so IoU isn't the
  right yardstick here.

### Still open

- **First-open class counts at 100k take 4.6-5.1 s** of background reading
  (once per dataset per machine; the index and the first image are ready long
  before).
- **The tree still lays out every row through the Python model** (about
  0.3 s per pass at 100k, a few passes per open). A flat list model or a
  native one in the 4.1 revamp would remove it.
- **Explorer repaint** costs about 6 ms per navigation step because of QSS
  `::item` styling; a painting delegate in the 4.1 visual revamp should cut it.

<details><summary>Notes from step 2.1 (kept for reference)</summary>



- **Index complete on a warm 100k reopen is 2 s** (target 1.5 s). The scan
  itself takes about 0.55 s; the rest is the GUI thread taking 50 chunks,
  mostly the tree laying out 100k rows through the Python model. A flat list
  model or a native one in the 4.1 revamp would remove most of it.
- **First-open class counts at 100k take 5 s** of background reading (once
  per dataset per machine; the index and the first image are ready at 1.5 s).
- **Explorer repaint** costs about 6 ms per navigation step because of QSS
  `::item` styling; a painting delegate in the 4.1 visual revamp should cut it.
- **Prefetch stops at 80% of the cache budget.** With full-HD frames
  (6.2 MB decoded) the cache passes 80% after about 33 images and prefetch
  never runs again: hit rate 0 and 1 of 8 window fills (2.2: window-aware
  eviction).

</details>
