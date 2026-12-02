# Model contract

Auto-annotation runs any ONNX model that follows the rules below. A new
model is a file swap: drop the `.onnx` into your models folder, pick it in
**Settings → Model**, done. No code changes.

`profannotate/core/inference/engine.py: validate_contract()` checks every
rule when a model is loaded. A model that breaks one is refused before it
runs, with the full list of problems, both in the auto-annotate error message
and on the Settings → Model tab. The bundled `models/wb_s_full100_best.onnx`
is the reference model, and the test suite checks that it passes.

## Where models come from

| Folder | Path |
|---|---|
| Bundled | `models/` next to the app (inside the binary for a packaged build) |
| Yours, Linux | `$XDG_DATA_HOME/profannotate/models` (usually `~/.local/share/profannotate/models`) |
| Yours, Windows | `%LOCALAPPDATA%\ProfAnnotate\models` |

Both folders are scanned every time the Model tab opens. **Choose…** picks a
file from anywhere else. The choice is stored in the `model/path` setting:
`""` for the bundled default, `bundled:<file>` for another bundled model, or
an absolute path.

## The rules

The model is a YOLO-style pose + segmentation head (Ultralytics `yolo
pose-seg` export layout): one class score block, mask coefficients and K
keypoints per anchor, plus mask prototypes.

### Input

- Exactly **one** input, `float32`, shape **`[batch, 3, height, width]`**, RGB,
  values in `[0, 1]`.
- Height and width are either dynamic or fixed at **640 × 640**. Images are
  letterboxed to 640 × 640 (aspect kept, grey `114` padding, centred) before
  inference.

### Outputs

Matched by name; a model with other names (Ultralytics' `output0`/`output1`)
is matched by rank instead.

| Name | Shape | Contents |
|---|---|---|
| `combined` | `[batch, 4 + nc + nm + 3K, anchors]` | per anchor: box `cx, cy, w, h` in input pixels; `nc` class scores (already sigmoid); `nm` mask coefficients; K × (`x`, `y`, `confidence`) keypoints in input pixels |
| `proto` | `[batch, nm, mh, mw]` | mask prototypes (any `mh × mw`; the bundled model uses 160 × 160) |

### Metadata (ONNX `metadata_props`)

| Key | Example | Rule |
|---|---|---|
| `kpt_shape` | `[133, 3]` | required; `[K, 3]` with K ≥ 1. The third value per keypoint is a confidence in `[0, 1]` |
| `nc` | `1` | required; number of classes, ≥ 1 |
| `nm` | `32` | required; number of mask prototypes, ≥ 1 |
| `names` | `{"0": "person"}` | optional; shown in Settings |

### Consistency

- Where the output shapes are fixed: the `combined` channel count equals
  `4 + nc + nm + 3K`, and the `proto` channel count equals `nm`.
- **K must match a registered keypoint schema** in
  `profannotate/config/skeleton.py`. Today that is `BODY_19` (K = 19) and
  `WHOLEBODY_133` (K = 133). Loading the model selects that schema, so the
  model's keypoint order must be the schema's order. A model with a new K
  needs its schema registered first: names, skeleton connections and
  left/right pairs.

## How the outputs are used

1. Confidence filter: the best class score must be at least 0.25
   (`MODEL_CONF_THRESHOLD`).
2. NMS (`cv2.dnn.NMSBoxes`, IoU 0.45, `MODEL_IOU_THRESHOLD`) over all
   classes together. The best score wins; equal scores keep the lower anchor
   index.
3. Kept boxes are mapped back through the letterbox and normalised to the
   original image. The class is the arg-max class score.
4. Keypoints get visibility **2** if their confidence is at least 0.5
   (`KEYPOINT_VIS_THRESHOLD`), **1** if it is above 0, and **0** if it is 0.
5. Masks, only when segmentation was asked for: sigmoid(coefficients ·
   prototypes), upsampled to 640, cropped to the box, letterbox removed,
   resized to the image, thresholded at 0.5. The largest outer contour,
   simplified (`approxPolyDP`, ε = 0.1% of its perimeter), becomes the polygon.

## Checking a new model

```bash
python - <<'EOF'
from profannotate.core.inference.engine import model_info
print(model_info("path/to/model.onnx"))   # 'contract': [] means it passes
EOF
python tools/bench_inference.py --model path/to/model.onnx --images path/to/photos
```

Or open **Settings → Model**, select it, and read the "Model contract" line.
