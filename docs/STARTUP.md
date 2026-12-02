# Startup and Tutorial

When the app starts, Prof. Annotate greets you on the splash screen while the window is built behind it. He is the app's guide: he narrates the tutorial, asks before anything destructive, and explains what went wrong when something does.

![Splash screen](./images/splashscreen.png)

Before a dataset is open, the canvas and the file explorer offer to open one (`Ctrl+O`) or create one from a folder of images.

![First start: open or create a dataset](./images/empty-state.png)

## The tutorial

On the first start Prof. offers a short tour. Replay it any time with **Tutorial** in the top bar.

![The tutorial's first page](./images/tutorial-start.png)

**Begin the Tour** starts it. `Enter` or **Next** moves on, **Back** returns a step, and **Skip Tutorial** ends it. Each step dims the window except the part it describes.

![A tutorial step: the inspector](./images/tutorial-step.jpg)

The nine steps:

1. **The top bar.** New dataset and Open on the left. On the right, Tutorial, Keys (every shortcut), Settings and Help.

   ![The top bar](./images/top-bar.png)

2. **The file explorer.** Your dataset's train and val images, coloured by state: green labelled, yellow unsaved, red without a label. `Ctrl+P` filters by name, and the menus filter by split and label state. On a shared dataset, the chips filter by progress mark and show each mark's count.

   ![The file explorer](./images/file-explorer.png)

3. **The stats panel.** Image counts, how much is annotated, every class with its instance and image counts and, on a shared dataset, each annotator's progress.

   ![The stats panel](./images/stats-panel.png)

4. **The tool strip.** Show or hide boxes, keypoints and masks (`Ctrl+1`–`Ctrl+3`); draw a box (`B`), keypoints (`K`) or a mask (`S`); **Auto** lets Prof. annotate the image (`Ctrl+Shift+A`); undo, redo and save on the right.

   ![The tool strip](./images/tool-strip.png)

5. **The canvas.** Where you draw and edit. Middle-click pans, the wheel zooms, `Esc` leaves a drawing mode. The banner in the corner shows the active mode.

   ![The canvas in box mode](./images/canvas.jpg)

6. **The navigation strip.** Previous and next (`A` / `D` or the arrow keys), the image's position, Next todo (`N`) on a shared dataset, and the dataset's progress.

   ![The navigation strip](./images/nav-strip.png)

7. **The inspector.** Five tabs: **Instances** (every instance on the image; click to select, double-click for its JSON), **data.yaml**, **JSON** (the selected instance, editable), **History** and **Git**.

   ![The JSON tab](./images/json-viewer.png)

   ![The data.yaml tab](./images/data-yaml.png)

8. **Prof.'s workshop.** Prof. works here while you annotate. Click its header to fold it away.

9. **The keybindings.** **Keys** in the top bar lists every shortcut.

![The end of the tutorial](./images/tutorial-conclusion.png)

---

<sub>Photos in these screenshots come from public datasets: WIDER FACE (CC BY-NC-ND 4.0) and OCHuman (image rights remain with their sources). They are shown to illustrate the app.</sub>
