"""
profannotate/core/collab
Collaboration on one dataset by several annotators (plan 3.1-3.4), with the
images kept outside git. Nothing here changes the YOLO files themselves; all
collaboration metadata lives in `.profannotate/` at the dataset root:

  dataset/                      git repo root (or a folder inside one)
    .gitignore                  /images  /.profannotate/local/  /data.local.yaml
    .gitattributes              .profannotate/log/*.jsonl merge=union
    data.yaml                   committed, without a machine-specific `path`
    labels/{train,val}/*.txt    committed, YOLO format unchanged
    images -> /mnt/share/ds/images     symlink (a junction on Windows), ignored
    .profannotate/
      project.json              format_version, schema id, created_at
      images.manifest           sorted "relpath<TAB>size<TAB>quickhash" lines
      log/<annotator>.jsonl     append-only events, one file per annotator
      local/                    per-machine state, ignored

  project     create / upgrade `.profannotate/`, link the images, export a
              data.local.yaml for training
  events      the per-annotator event logs and the per-image state folded
              from them (status, claim); conflict-free by construction
  claims      soft locks: claim the next N todo images, my batch, next todo
  manifest    the images manifest and the check of linked images against it
  precommit   label checks run before a commit
  summary     the auto-generated commit message
  resume      where each annotator left off, per machine

Git itself is optional: a dataset without git still gets statuses, claims and
resume through the same files. The git side is core.git.repo.
"""
