# Usage

## The Window
- **Top bar:** New dataset and Open on the left; Tutorial, Keys (every shortcut), Settings and Help on the right. On a narrow window the right-hand buttons keep only their icons; hover any button for its name and shortcut.
- **Left:** the file explorer — the filter bar, and on a shared dataset the status chips (All, Todo, Done, Review, Fix, Skip, each with its count; a click lists only those images) — above the dataset stats.
- **Centre:** the tool strip above the canvas (show or hide boxes, keypoints and masks; draw a box, keypoints or a mask; Auto to auto-annotate; undo, redo, save), and below it the navigation strip (previous / next, the image's position, Next todo on a shared dataset, and the dataset's progress: labelled images, or images marked done on a shared dataset).
- **Right:** the inspector tabs — **Instances**, **data.yaml**, **JSON**, **History** and **Git** — over Prof.'s workshop. Only the open tab shows its name; hover the others. Click the workshop's header to fold it away (the window remembers it, and the tab you had open).

Before a dataset is open, the canvas and the explorer offer to open or create one.

![The main window](./images/demo-interface.jpg)

## File Selection and Navigation
The annotator can navigate through the train and val folder images using both the ```arrow keys``` and the file explorer sections. In the file explorer sections the annotator can ```left click``` on the choice of image file to open it on the canvas, the annotation file of the same is automatically loaded (if it exists then the file name will be shown in green color, else in red color) and the overlay is provided on the image in the canvas. The annotator can also choose to navigate between the image files by pressing the ```right-arrow-key``` or the ```left-arrow-key```, moving swiftly between image files.

The filter bar above the file list narrows it down. Type part of a file name (```Ctrl+p``` jumps there), and pick a split and a label state (labelled, unlabelled, or with unsaved edits); on a shared dataset also a progress mark (the status chips: todo, done, review, fix, skip) and whose claim it is. While a filter is on, the arrow keys step only through the listed images, and the image on the canvas stays highlighted when it is listed. ```Enter``` opens the first match if the current image isn't listed and returns to the canvas; ```Esc``` clears the text, and a second ```Esc``` returns to the canvas. A row stays listed when its state changes under the filter (saving an "unlabelled" image doesn't make it vanish); the filter is re-applied when you change it.

Reopening a dataset returns to the image and the filter you had when you left it.

## Progress Marks, Claims and Sharing
Mark the image on the canvas done with ```Ctrl+Enter``` (it moves on to the next todo image; an image with nothing to annotate gets an empty label file), skip it with ```Ctrl+Shift+x```, flag it for review with ```Ctrl+Shift+r``` or as needing a fix with ```Ctrl+Shift+f```; ```Ctrl+Shift+u``` clears the mark. The explorer shows the marks (✓ ? – !) and the stats panel counts them. ```Ctrl+Shift+c``` claims the next batch of todo images and ```n``` walks through them. Marks are kept in the dataset's `.profannotate/` folder, with or without git. To share a dataset with other annotators through git (labels and marks synced, images kept outside git), see [COLLABORATION.md](COLLABORATION.md).

The right-hand inspector has five tabs: **Instances** (every instance on the image with its class, box, keypoint count and mask; click one to select it on the canvas, double-click to open its JSON), **data.yaml** (the dataset's config; ```Ctrl+s``` saves, and the tab shows • while there are unsaved edits), **JSON** (the selected instance, editable), **History** (the committed versions of the image's label; pick one to compare it with the canvas and ```Enter``` to restore it) and **Git** (source control for a shared dataset).

If the label on the canvas changes on disk while it is open, it is reloaded (you are asked first if you have unsaved edits), and saving over a label that changed since it was read asks before overwriting it.
-
## Editing Existing Annotations
After the annotator has already opened the image file they wish to edit, they must click on the bbox or entity whose annotations they wish to edit on the canvas by ```left-click``` of the mouse. The respective annotation value opens on the JSON display and the annotator now has the options to edit the annotations by directly dragging the points or bbox corners to edit it or changing the values through the JSON file. The border of the canvas and the file name currently being edited will start to appear in the color yellow which means editing/changes are under progress. After making the annotations, the software checks it for proper validity, which is basically checking if the keypoints and/or the segmentation mask points lie within the bounding box. If the validation fails the annotator is displayed an error message, warning the annotator that one or more entities do not have properly oriented annotations. After the message is closed all such entities are marked out by red bounding boxes and the annotator can fix the annotations. The annotator saves the edited annotations with the keybindings ```Ctrl+s```  which saves the annotations on the respective label file on the disk. When reloaded the label file with the annotation is used for the overlay. The annotator can also delete particular points (they can be segmentation mask outline points or body keypoints) using the ```Delete``` key and undo their operations with ```Ctrl+z``` keybinding; ```Ctrl+Shift+z``` redoes what was undone (until the next edit).
 
## Drawing Annotations from Scratch Manually
When the annotator wishes to draw annotations from scratch manually they can choose to draw, bounding box or keypoints or segmentation outline points. However they can only draw one modality at a given time, but can easily toggle the drawing mode using the keybindings for them. Please follow the following steps for each modality:
 
1. Drawing the bounding box: The annotator must ```left-click``` on the canvas, then press the ```b``` key on their keyboard, this activates the drawing fucntionality in bbox mode, allowing the annotator to hold and drag to draw a bounding box accross their image.
 
2. Drawing the keypoints: The annotator must ```left-click``` on the bounding box of the entity for whom they wish to draw keypoints, then press the ```k``` key on the keyboard. During the creation of the new dataset, or opening a dataset without labels the annotator is enquired about the list of keypoints they wish to keep for the dataset. The data.yaml generated from this is used to provide the annotator a sequence in which they can draw keypoints. For eg if the annotator has chosen to draw the nose, left_eye and right_eye keypoints then when they activate the keypoint drawing tool, they will automatically be allowed to first draw the nose keypoint, followed by the left_eye and the right_eye. Now it might be the case that for some entities a few kpts may not be visible correctly, for those keypoints the annotator can ```right-click``` on their mouse to skip that specific keypoint. If they re-draw a keypoint while it already exists the latest overwrites the old annotation, however it is undoable with ```Ctrl+z``` keybinding. After drawing the last keypoint the current drawable keypoint circles back to being the first keypoint, i.e. in the previous example, after drawing the nose, left_eye and right_eye, the annotaor will be again be able to re-draw the nose. The place the annotation keypoint the annotator simply hovers over to the correct location and does ```left-click``` on their mouse to draw that keypoint, after which they current keypoint to be drawn switches to the next keypoint. The skeleton for the entity joining the keypoints is drawn by the software itself, adapting to the available keypoints.
 
3. Drawing the segmentation mask outline: The annotator must ```left-click``` on the bounding box of the entity for whom they wish to draw the segmentation mask outline, then press the ```s``` key on the keyboard. The annotator can then start drawing the segmentation outline my tracing the outline of the entity, ```left-click``` on the mouse as they go to draw the next point to change trajectory of the mask outline. The annotator can do the ```double-left-click``` on their mouse to end drawing and the last segmentation outline point is automatically joined with the first to complete the mask.
 
4. Escaping from the drawing mode: The annotator can simply press the ```Esc``` key to escape from the drawing mode by exiting the tool.
 
## Auto Annotation for Single Image
**Auto** in the tool strip (or ```Ctrl+Shift+a```) asks which modalities to fill in, then Prof. annotates the image and draws his proposal over your own instances (NEW over OLD). ```Enter``` accepts it as one undoable edit, ```Esc``` rejects it; ```Ctrl+s``` saves. Every proposed keypoint and mask point lies inside its box, so an accepted proposal saves without fixes. Uncertain keypoints outside a person's box are left out, and a confidently seen one widens the box. The model stays loaded for a while (Settings → Performance), so the next auto-annotation is faster.

![Prof.'s proposal over the image](./images/auto-annotate.jpg)

Prof.'s questions and messages all look like this: what will happen, what went wrong and how to fix it, and the default choice highlighted (```Enter``` takes it, ```Esc``` cancels).

![Confirm, error, progress and auto-annotate dialogs](./images/dialogs.png)

## Settings
The Settings button in the top bar (or ```Ctrl+,```) opens the settings, in five tabs:

- General: the annotator's name and email, recorded with their work when a dataset is shared through git (left empty, the name and email from the git configuration are used), and how many images a claim takes.
- Appearance: the UI scale and the base font size, applied the next time the app starts.
- Performance: the number of threads auto-annotation uses, how long the model stays loaded after an auto-annotation ("Keep model loaded", 2 minutes by default; it takes about 200 MB while loaded, and the next auto-annotation is faster), the size of the decoded-image cache, and the prefetch window (how many neighbouring images are decoded ahead). These apply at once.
- Model: which ONNX model auto-annotation uses. The list shows the bundled model and every `.onnx` file in your models folder ("Open my models folder"; `~/.local/share/profannotate/models` on Linux, `%LOCALAPPDATA%\ProfAnnotate\models` on Windows), so a new model needs no code change. Choose… picks one elsewhere. Each model's keypoint count, classes and input size are shown, and a model that doesn't meet the [model contract](MODEL_CONTRACT.md) is refused with the reasons.

![Settings: the model picker](./images/settings-model.png)
- Integration (Linux): whether the app keeps its entry in the application menu (see SETUP.md).

All key bindings are listed under Keys in the top bar.

---

<sub>Photos in these screenshots come from public datasets: WIDER FACE (CC BY-NC-ND 4.0) and OCHuman (image rights remain with their sources). They are shown to illustrate the app.</sub>
