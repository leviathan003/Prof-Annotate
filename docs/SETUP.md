# Setup Instructions
To setup and start the application the user may follow multiple approaches:

1. Using the venv and source code (Manual Approach): If the user has cloned the repo, it is necessary to setup the venv with all the necessary dependencies, after which the user can run main.py to launch the application.
Following are the steps for the same:

1.1. Open a terminal in the cloned repository directory. 
</br>
1.2. Make a venv using python and activate the venv
```
bash

python3 -m venv .venv
source .venv/bin/activate        # Linux
.venv\Scripts\activate           # Windows
```
1.3. Upgrade pip
```
bash

pip install --upgrade pip
```
1.4. Install dependencies

Prof Annotate runs inference on the CPU (no GPU or CUDA needed):
```
bash

pip install -r requirements.txt
```

1.5. Place the ONNX model

Download or copy wb_s_full100_best.onnx into the models/ directory:
```
bash

profannotate/
└── models/
    └── wb_s_full100_best.onnx # Currently included in the repository
```
The application will start without it, but auto-annotation will not work.
1.6. Run
```
bash

python main.py
```
2. Using the setup script (Automated Setup): The user can also directly setup the env by running the setup script in the /scripts/setup.sh dir.
```
bash

bash scripts/setup.sh          # runtime dependencies into ./.venv
bash scripts/setup.sh --dev    # + dev tools (pytest, pytest-qt, pytest-cov, ruff)
```

3. Using the prebuilt binaries: download the file for your platform from the Releases section.

- **Linux** — `ProfAnnotate-linux-x86_64`, a single portable executable for any x86_64 distro with glibc 2.28 or newer (Ubuntu 18.04+, Debian 10+, Fedora, Arch, …), on Hyprland, KDE, GNOME or X11. Mark it executable once, then double-click it or run it from a terminal:
```
bash

chmod +x ProfAnnotate-linux-x86_64
./ProfAnnotate-linux-x86_64
```
- **Windows** — `ProfAnnotate-windows-x64.exe`, a single portable executable. Download and double-click; if SmartScreen warns about an unsigned app, choose *More info → Run anyway*.

Both builds are CPU-only and need no GPU, drivers or installation.

After complete setup the user will be greeted by the following splashscreen on starting the application.

![App Screenshot](./images/splashscreen.png)

## Where Prof Annotate keeps its files

| What | Linux | Windows |
|---|---|---|
| Settings (`settings.ini`, window layout) | `~/.config/profannotate/` | `%APPDATA%\ProfAnnotate\` |
| Crash-recovery sessions, logs | `~/.local/state/profannotate/` | `%LOCALAPPDATA%\ProfAnnotate\state\` |
| Index cache (always safe to delete) | `~/.cache/profannotate/` | `%LOCALAPPDATA%\ProfAnnotate\cache\` |

The `XDG_CONFIG_HOME`, `XDG_STATE_HOME` and `XDG_CACHE_HOME` variables move the Linux locations as usual. Versions before 2.0 kept everything in `~/.profannotate`; the first start of 2.0 brings the preferences, the window layout and any unsaved sessions over, and leaves the old folder in place.

## Application menu and icon (Linux)

The portable Linux binary adds itself to the application menu on its first run: it writes `~/.local/share/applications/io.github.leviathan003.ProfAnnotate.desktop` and the app icon under `~/.local/share/icons/hicolor/`. If the binary is moved, the entry is updated the next time it starts. Wayland compositors (Hyprland, KDE, GNOME) take the window's icon from this entry, since Wayland has no per-window icon. Settings > Integration turns this off, removes the entry, or adds it for a copy run from source.

