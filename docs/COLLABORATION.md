# Collaboration

Several annotators can work on one dataset through git. Labels, `data.yaml`
and everyone's progress marks are committed; **images stay out of git**.
Each machine points the dataset's `images` folder at its own copy of the
shared images (a network share, a synced folder, a copied disk).

Nothing here changes the YOLO files: `labels/` and `data.yaml` stay exactly
what training tools expect. Everything the app adds lives in `.profannotate/`.

You need `git` installed (Arch `sudo pacman -S git`, Ubuntu/Debian
`sudo apt install git`, Fedora `sudo dnf install git`, Windows
<https://git-scm.com/download/win>). Without git, progress marks and resume
still work on one machine; only syncing needs git.

## Layout of a shared dataset

```
dataset/                      ← git repository
  .gitignore                  ← /images  /.profannotate/local/  /data.local.yaml
  .gitattributes              ← .profannotate/log/*.jsonl merge=union
  data.yaml                   ← committed, without a machine-specific `path`
  labels/{train,val}/*.txt    ← committed, YOLO format
  images  →  /mnt/share/ds/images   (link; never committed)
  .profannotate/
    project.json              ← format version, keypoint schema
    images.manifest           ← every image's size and fingerprint
    log/<annotator>.jsonl     ← each annotator's progress marks and claims
    local/                    ← per-machine, not committed
```

Each annotator only ever appends to their own log file, so logs never
conflict; `merge=union` covers the case of one person on two machines.

## Sharing a dataset (once)

1. Open the dataset, open the **Git** tab in the right-hand inspector and
   click **Share this dataset**. The app runs `git init` (unless the dataset is
   already in a repository), creates `.profannotate/`, `.gitignore` and
   `.gitattributes`, removes the machine path from `data.yaml`, fingerprints
   every image into `images.manifest` and makes the first commit.
2. Create an empty repository on your git host (GitHub, GitLab, Gitea, a bare
   repository on a server) and paste its URL into **Remote URL**, then
   **Add remote**.
3. **Sync** (`Ctrl+Shift+S`) pushes it.

Put the images somewhere every annotator can reach.

## Joining

1. `git clone <url> dataset` (the app uses your normal git credentials and
   ssh keys).
2. Open the folder in the app. It notices the images are missing and asks
   for **this machine's** images folder; it links `images` to it (a symlink on
   Linux, a junction on Windows) and checks a sample of the images against the
   manifest. Missing or changed images are reported, not fatal.
3. Set your name and email under **Settings → General** (they default to your
   git identity). They name your log file and author your commits.

**Link images…**, **Verify** and **New manifest** in the Git tab
redo these steps at any time.

## Marking progress

| Action | Keys |
|---|---|
| Mark done, go to the next todo image | `Ctrl+Enter` |
| Mark skip, go to the next todo image | `Ctrl+Shift+X` |
| Mark for review | `Ctrl+Shift+R` |
| Mark needs fix | `Ctrl+Shift+F` |
| Clear the mark (back to todo) | `Ctrl+Shift+U` |
| Claim the next batch of todo images | `Ctrl+Shift+C` |
| Release my unfinished claims | `Ctrl+Shift+J` |
| Next todo image in my batch | `N` |
| Sync | `Ctrl+Shift+S` |

- **Done** saves the image first. An image with no instances gets an empty
  label file, so "annotated, nothing there" is different from "not started".
- **Claims are soft.** A claim tells the others you are on those images once
  you sync; nothing is locked. Editing an image someone else claimed shows a
  warning in the status bar. The batch size is under Settings → General.
- The explorer shows each mark (`✓` done, `?` review, `–` skip, `!` needs
  fix) and who holds a claim (`@me`, `@bob`), and filters by both. The stats
  panel counts the marks and shows each annotator's progress.
- **Resume:** reopening a dataset returns to the image and the explorer filter
  you had, per machine and annotator.

## Syncing

Everything below happens in the inspector's **Git** tab: the branch and how far it is ahead of or behind the remote, the generated commit message, Sync, and a log of what happened. On a shared dataset the explorer's status chips count each progress mark, and **Next todo** in the navigation strip walks through your batch.

![A shared dataset: the Git tab, status chips and progress](./images/git-tab.jpg)

**Sync** saves the canvas, then:

1. checks every changed label: it must parse and match `data.yaml`'s
   keypoint count. A failure blocks the commit and lists the files;
2. commits the dataset's labels, logs, `data.yaml` and project files as you,
   with a generated message such as `annotate: 34 done, 3 review (train)
   [alice-at-lab.org]` (type your own in the box to replace it);
3. pulls the others' work (`pull --rebase`) and pushes.

Pulled changes appear at once: changed labels update the explorer, the stats
and (if it has no unsaved edits) the canvas; other annotators' marks show up;
a changed `data.yaml` reloads the dataset. A `git pull` made in a terminal
is picked up the same way. If someone else pushed while you were syncing, the
push is refused and the next Sync pulls their work first.

**Commit** commits without pulling or pushing, for working offline; the next
Sync sends everything.

## Conflicts

When you and someone else changed the same file, the pull stops and the
Git tab lists it. For each one:

- **Keep mine** or **Take theirs**, or
- **Open on canvas**: your version is shown with theirs drawn over it. `Enter`
  takes theirs, `Esc` keeps yours; edit as needed and `Ctrl+S` saves the merge.

Then **Continue sync**; while any file still holds both versions, Continue
says so and keeps the list open. **Abort** undoes the pull and keeps your
commits.

![A conflict: your version with theirs drawn over it](./images/conflict.jpg)

- **`data.yaml` in conflict:** it isn't a label, so keep yours or take
  theirs. The dataset reloads with the new classes and keypoints once it is
  settled, never from the file while it holds both versions.
- **The app closed mid-conflict** (crash, power cut): reopening the dataset
  shows the same conflict list with Continue and Abort.
- **Deleted on one side, edited on the other:** keep mine restores your
  edit; take theirs takes the deletion.

## History

The **History** tab lists the commits that changed the current image's label.
Pick one to draw that version over the canvas (instances are paired by their
boxes); `Enter` restores it as one undoable edit, `Esc` closes it.

![History: a past version over the canvas](./images/history.jpg)

## Labels changed outside the app

If the label on the canvas changes on disk (another program, a sync), the app
reloads it, asking first if you have unsaved edits. Saving over a label that
changed since it was read asks before overwriting it.

## Training on a shared dataset

The committed `data.yaml` has no `path`, which current Ultralytics resolves
next to the yaml file. For tools that need an absolute path, **Export**
(`Ctrl+Shift+E`) writes `data.local.yaml` with this machine's path (never
committed) and offers to create the empty label files some tools expect.

## Limits

- Images are never compared pixel by pixel; the manifest checks size and a
  fingerprint of each file's first and last 64 KB.
- If the images folder can't be linked (a file system without symlinks or
  junctions), copy or mount the images at `dataset/images` instead.
- Timestamps decide which mark wins when two annotators mark the same image,
  so keep machine clocks roughly right.

---

<sub>Photos in these screenshots come from public datasets: WIDER FACE (CC BY-NC-ND 4.0) and OCHuman (image rights remain with their sources). They are shown to illustrate the app.</sub>
