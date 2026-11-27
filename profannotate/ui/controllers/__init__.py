"""
profannotate/ui/controllers
What the main window does, split by concern. Each controller is a QObject
parented to the window (so worker signals reach it on the GUI thread) and
reaches the widgets and the other controllers through the window:

  dataset     open / create / reshuffle / convert, the streamed index load,
              keypoint prompts, dataset-wide operations and their undo
  nav         the current image, arrow keys, explorer clicks, prefetch window
  session     unsaved edits: autosave, crash recovery, undo/redo, JSON edits
  inference   single-image and bulk auto-annotation
  layout      splitter sizes and window geometry
  progress    the Professor's progress dialog shared by long operations
"""
