# Prof Annotate

![App Screenshot](docs/images/demo-interface.png)

Prof Annotate is a terminal style software made with PySide6, for making a easier approach to data annotation for human datasets. Currently focused on human only datasets, working with detection, pose and segmentation, I plan to add more features and support for other datasets as well. The focus point arises as the auto-annotation model (a custom YOLO11 whole-body seg-pose model) is primarily trained on human datasets, therefore can only auto annotate human images but with some caveats in accuracy due to its lightweight nature. However if the user wishes they can manually annotate any image according to their use case for detection, classification and segmentation, for pose there are 133 whole-body keypoints (COCO-WholeBody: body, face, hands and feet) that are made with human pose kpts in mind, they will be subject to improvement in upcoming updates. 

Releases ship two portable, CPU-only downloads: a single Linux x86_64 binary (`ProfAnnotate-linux-x86_64`, any distro with glibc ≥ 2.28 — Hyprland, KDE, GNOME or X11) and a single Windows executable. No GPU, drivers or installation needed. On its first run the Linux binary adds itself to the application menu with its icon (see [docs/SETUP.md](docs/SETUP.md)).

**Windows:** the prebuilt portable `ProfAnnotate-windows-x64.exe` is published in the Releases section — just download and run. Both binaries are built automatically via GitHub Actions; to build one locally see [Building the binaries](#building-the-binaries).

Currently the build doesnt support aarch64(Raspberry Pi devices), but that is a future target to achieve as well.

## Requirements

- Python >= 3.10
- pip >= 23
- Git
- Linux x86_64 or Windows x64 (inference runs on the CPU; no GPU required)

---

## Quick Start

```
git clone <repo-url> profannotate
cd profannotate
bash scripts/setup.sh
```

Then launch:

```
source .venv/bin/activate
python main.py
```
---

## Manual Setup

### 1. Create and activate a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate        # Linux
.venv\Scripts\activate           # Windows
```

### 2. Upgrade pip

```bash
pip install --upgrade pip
```

### 3. Install dependencies

```bash
pip install -e .            # add [dev] for pytest/ruff, [build] for Nuitka
```

### 4. Place the ONNX model

Download or copy wb_s_full100_best.onnx into the models/ directory:

```
profannotate/
└── models/
    └── wb_s_full100_best.onnx
```

The application will start without it, but auto-annotation will not work.

### 5. Run

```bash
python main.py
```

---

## Building the binaries

Both release artifacts are Nuitka onefile builds driven by `build/nuitka_build.py`
(CPU-only; the app icon is embedded / bundled). Install the build extras first:

```bash
pip install -e ".[build]"
```

**Linux** — for a portable binary (glibc 2.28 baseline) build inside the manylinux
container (needs Docker); or build against your host's glibc with the second command:

```bash
bash build/build_in_container.sh      # -> ProfAnnotate-linux-x86_64
bash build/build_linux.sh             # host build, from an activated env
```

**Windows**:

```bat
python build\build_windows.py         REM -> ProfAnnotate-windows-x64.exe
```

Nuitka downloads its own C toolchain (MinGW64) on first run on Windows. The same
scripts run in CI — see `.github/workflows/release.yml`.

## Project Structure

```
profannotate/
├── main.py
├── docs/                   Detailed documentations on software
├── scripts/
│   └── setup.sh
├── assets/                 Fonts, icons (SVG master + PNGs), QSS theme
├── models/                 ONNX model (wb_s_full100_best.onnx)
├── packaging/linux/        .desktop template (menu entry + icon on Linux)
├── profannotate/
│   ├── config/             constants, shortcut registry, skeleton
│   ├── core/
│   │   ├── annotation/     models, parser, writer, undo
│   │   ├── dataset/        loader, validator, yaml_handler, wizard worker
│   │   ├── inference/      ONNX engine, postprocess, filter
│   │   ├── git/            git CLI wrapper (status, commit, pull, push, conflicts)
│   │   ├── collab/         shared datasets: progress logs, claims, manifest, resume
│   │   └── recovery/       autosave / session restore
│   ├── utils/              settings, per-user paths, desktop integration
│   └── ui/
│       ├── main_window.py  builds the panels and wires the controllers
│       ├── controllers/    dataset, navigation, session, inference, layout, collab, scm
│       ├── workers.py      background threads and their shutdown
│       ├── tutorial.py
│       ├── prof_annotate.py
│       ├── prof_watcher.py
│       ├── dialogs/
│       ├── drawing/
│       ├── overlays/
│       └── widgets/
└── tests/
```

## Usage
For extensive usage documentation please refer to the docs dir of the project: [USAGE.md](docs/USAGE.md) for annotating, and [COLLABORATION.md](docs/COLLABORATION.md) for sharing a dataset between annotators through git (images stay outside git).

---

## License

GPL v2 — see LICENSE.
