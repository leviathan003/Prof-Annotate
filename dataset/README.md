# Test dataset

A small YOLO pose dataset (8 train, 2 val) that the test suite and manual runs
use: `python main.py`, then open this folder.

- **Labels are real.** They were copied unchanged from the 19-keypoint
  fine-tune dataset: class 0 (person), a box, then 19 `x y v` keypoint triplets
  per line. Visibility is 0 (missing), 1 (occluded) or 2 (visible). Images
  hold 1 to about 40 people.
- **Images are stand-ins.** Each JPEG is generated at the original image's size:
  a gradient with faint boxes and skeletons drawn from its label. No
  photographs are included.
- Only labels of images from public datasets (WIDER FACE, OCHuman) were used.
- `data.yaml` is the source dataset's file without its machine-specific `path`.

Tests copy this folder to a temp dir (`sample_dataset` fixture) and never write
here. Regenerate with:

    python scripts/make_fixture_dataset.py /path/to/finetune/19kpts_tune

## Provenance

| fixture image | instances | label taken from | label source |
|---|---|---|---|
| train/train_001.jpg (1024x1543) | 1 | train/train_14614.jpg | wider_train |
| train/train_002.jpg (550x825) | 2 | train/train_8621.jpg | ochuman |
| train/train_003.jpg (1024x768) | 3 | train/train_9506.jpg | wider_train |
| train/train_004.jpg (1024x701) | 5 | train/train_8484.jpg | wider_train |
| train/train_005.jpg (1024x535) | 8 | train/train_12333.jpg | wider_train |
| train/train_006.jpg (1024x792) | 12 | train/train_7668.jpg | wider_train |
| train/train_007.jpg (1024x680) | 20 | train/train_11362.jpg | wider_train |
| train/train_008.jpg (1024x557) | 40 | train/train_670.jpg | wider_train |
| val/val_001.jpg (950x633) | 2 | val/val_3125.jpg | ochuman |
| val/val_002.jpg (1024x1389) | 6 | val/val_1712.jpg | wider_val |
