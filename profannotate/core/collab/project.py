"""
profannotate/core/collab/project.py
The `.profannotate/` folder of a collaborative dataset: create or upgrade it,
keep the dataset's .gitignore / .gitattributes right, link the shared images
folder in, and export a data.local.yaml for training.

Images stay outside git. Each annotator's clone gets an `images` link to the
shared image folder: a symlink on Linux, a junction on Windows (no admin
rights needed, unlike a symlink there). Git sees a symlink as a file, so the
ignore pattern is `/images`, not `images/` (which only matches directories).

The committed data.yaml has no `path` key (an absolute path is one machine's);
Ultralytics then resolves the splits relative to the yaml itself.
`export_for_training` writes a git-ignored data.local.yaml that does carry
the absolute path, for tools that need it.
"""

from __future__ import annotations

import json
import logging
import os
import re
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from profannotate.config.constants import APP_VERSION, DATA_YAML_FILENAME, YOLO_IMAGES_SUBDIR
from profannotate.utils.fs import atomic_write_text

logger = logging.getLogger(__name__)

PROJECT_DIR = ".profannotate"
FORMAT_VERSION = 1
PROJECT_FILE = "project.json"
LOCAL_YAML = "data.local.yaml"

GITIGNORE_LINES = ("/images", "/.profannotate/local/", f"/{LOCAL_YAML}")
GITATTRIBUTES_LINES = (".profannotate/log/*.jsonl merge=union",)


class LinkError(RuntimeError):
    """The images folder could not be linked; the message says why."""


@dataclass(frozen=True)
class ProjectInfo:
    format_version: int
    schema: str
    created_at: str
    app_version: str


# ── Locations ─────────────────────────────────────────────────────────────────


def project_dir(root: str | Path) -> Path:
    return Path(root) / PROJECT_DIR


def log_dir(root: str | Path) -> Path:
    return project_dir(root) / "log"


def local_dir(root: str | Path) -> Path:
    """Per-machine state inside the project (git-ignored)."""
    return project_dir(root) / "local"


def images_dir(root: str | Path) -> Path:
    return Path(root) / YOLO_IMAGES_SUBDIR


# ── project.json ──────────────────────────────────────────────────────────────


def is_project(root: str | Path) -> bool:
    return (project_dir(root) / PROJECT_FILE).is_file()


def read_project(root: str | Path) -> ProjectInfo | None:
    """project.json, or None when it is missing or unreadable."""
    try:
        data = json.loads((project_dir(root) / PROJECT_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    try:
        version = int(data.get("format_version", 0))
    except (TypeError, ValueError):
        return None
    return ProjectInfo(
        format_version=version,
        schema=str(data.get("schema", "")),
        created_at=str(data.get("created_at", "")),
        app_version=str(data.get("app_version", "")),
    )


def _write_project(root: Path, info: ProjectInfo) -> None:
    payload = {
        "format_version": info.format_version,
        "schema": info.schema,
        "created_at": info.created_at,
        "app_version": info.app_version,
    }
    atomic_write_text(
        project_dir(root) / PROJECT_FILE, json.dumps(payload, indent=2) + "\n", mkdir=True
    )


def schema_id_for(root: str | Path) -> str:
    """The keypoint layout named in project.json, derived from data.yaml's
    kpt_shape: a registered schema's name ("wholebody133", "body19"),
    "bbox" for 0 keypoints, "kpt<N>" otherwise, "" when undeclared."""
    from profannotate.config.skeleton import schema_for_kpt_count
    from profannotate.core.dataset.yaml_handler import load_yaml

    shape = load_yaml(root).get("kpt_shape")
    try:
        n = int(shape[0])  # type: ignore[index]
    except (TypeError, ValueError, IndexError, KeyError):
        return ""
    if n == 0:
        return "bbox"
    schema = schema_for_kpt_count(n)
    return schema.name if schema is not None else f"kpt{n}"


def init_project(root: str | Path, *, schema: str = "") -> ProjectInfo:
    """Make `root` a collaborative dataset, or bring an existing project up to
    date. Idempotent: an existing project.json keeps its schema and creation
    time (only its format version is raised), user lines in .gitignore /
    .gitattributes are kept and only missing lines are appended, and
    data.yaml is rewritten without its `path`."""
    root = Path(root)
    existing = read_project(root)
    if existing is not None:
        info = ProjectInfo(
            format_version=max(existing.format_version, FORMAT_VERSION),
            schema=existing.schema or schema or schema_id_for(root),
            created_at=existing.created_at or _now_iso(),
            app_version=existing.app_version or APP_VERSION,
        )
    else:
        info = ProjectInfo(
            format_version=FORMAT_VERSION,
            schema=schema or schema_id_for(root),
            created_at=_now_iso(),
            app_version=APP_VERSION,
        )
    if info != existing:
        _write_project(root, info)
    log_dir(root).mkdir(parents=True, exist_ok=True)
    local_dir(root).mkdir(parents=True, exist_ok=True)
    _merge_lines(root / ".gitignore", GITIGNORE_LINES)
    _merge_lines(root / ".gitattributes", GITATTRIBUTES_LINES)
    _strip_yaml_path(root)
    return info


def upgrade_project(root: str | Path) -> bool:
    """Raise an older project's format to the current one. True when it was
    upgraded (False: not a project, or already current)."""
    info = read_project(root)
    if info is None or info.format_version >= FORMAT_VERSION:
        return False
    init_project(root)
    return True


def _now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _merge_lines(path: Path, lines: tuple[str, ...]) -> bool:
    """Append the `lines` missing from the text file at `path` (created if
    needed). True when the file changed."""
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        text = ""
    present = {ln.strip() for ln in text.splitlines()}
    missing = [ln for ln in lines if ln not in present]
    if not missing:
        return False
    if text and not text.endswith("\n"):
        text += "\n"
    if text:
        text += "\n"
    text += "# Prof Annotate collaboration\n" + "".join(f"{ln}\n" for ln in missing)
    atomic_write_text(path, text)
    return True


def _strip_yaml_path(root: Path) -> None:
    """Re-save data.yaml so its `path` goes (save_yaml drops it in a project)."""
    from profannotate.core.dataset.yaml_handler import load_yaml, save_yaml

    if not (root / DATA_YAML_FILENAME).is_file():
        return
    data = load_yaml(root)
    if "path" in data:
        save_yaml(root, data)


# ── Annotator identity ────────────────────────────────────────────────────────


def annotator_id(name: str, email: str) -> str:
    """A stable, filename-safe and readable id for an annotator's event log:
    the email (or the name) lowercased, '@' spelled out and everything outside
    [a-z0-9._-] turned into '-'. ("Alice", "alice@lab.org") → "alice-at-lab.org"."""
    raw = (email or "").strip() or (name or "").strip()
    raw = raw.lower().replace("@", "-at-")
    slug = re.sub(r"[^a-z0-9._-]+", "-", raw).strip("-.")
    slug = re.sub(r"-{2,}", "-", slug)
    return slug or "annotator"


# ── Linking the shared images ─────────────────────────────────────────────────


def _is_link(path: Path) -> bool:
    """A symlink, or on Windows a junction (which is_symlink doesn't report)."""
    if path.is_symlink():
        return True
    is_junction = getattr(path, "is_junction", None)  # Python 3.12+
    if is_junction is not None:
        try:
            return bool(is_junction())
        except OSError:
            return False
    return False


def images_linked(root: str | Path) -> bool:
    """`root/images` is a directory, or a link that resolves to one."""
    return images_dir(root).is_dir()


def images_link_target(root: str | Path) -> Path | None:
    """Where the `images` link points (resolved), or None when it is no link."""
    link = images_dir(root)
    if not _is_link(link):
        return None
    try:
        return Path(os.path.realpath(link))
    except OSError:
        return None


def _remove_link(link: Path) -> None:
    if sys.platform == "win32" and not link.is_symlink():
        os.rmdir(link)  # a junction is removed like an empty directory
    else:
        link.unlink()


def link_images(root: str | Path, target: str | Path) -> str:
    """Point `root/images` at the shared image folder `target`. Returns how:
    "symlink" or "junction". An existing link is replaced; an existing empty
    folder is removed first; a real folder with files is never touched."""
    root = Path(root)
    target = Path(target).expanduser()
    if not target.is_dir():
        raise LinkError(f"{target} is not a folder.")
    target = target.resolve()
    if not any((target / split).is_dir() for split in ("train", "val")):
        raise LinkError(
            f"{target} has no train/ or val/ folder. Choose the folder that holds the "
            "dataset's image splits (the one that was <dataset>/images)."
        )
    link = images_dir(root)
    if target == link.resolve() and not _is_link(link):
        raise LinkError(f"{target} is this dataset's own images folder.")
    if _is_link(link):
        try:
            _remove_link(link)
        except OSError as exc:
            raise LinkError(f"Could not replace the existing images link: {exc}") from exc
    elif link.is_dir():
        if any(link.iterdir()):
            raise LinkError(
                f"{link} already has an images folder with files in it. Move it away "
                "first if the shared folder should replace it."
            )
        link.rmdir()
    elif link.exists():
        raise LinkError(f"{link} exists and is not a folder.")

    if sys.platform == "win32":
        try:
            import _winapi

            _winapi.CreateJunction(str(target), str(link))
            return "junction"
        except (ImportError, OSError) as exc:
            logger.info("Junction failed (%s); trying a directory symlink", exc)
    try:
        os.symlink(target, link, target_is_directory=True)
    except OSError as exc:
        raise LinkError(
            f"Could not create the images link: {exc}. On Windows, a symlink needs "
            "Developer Mode or administrator rights."
        ) from exc
    return "symlink"


def unlink_images(root: str | Path) -> bool:
    """Remove the `images` link (never a real folder). True when removed."""
    link = images_dir(root)
    if not _is_link(link):
        return False
    _remove_link(link)
    return True


# ── Export for training ───────────────────────────────────────────────────────


def export_for_training(root: str | Path) -> Path:
    """Write the git-ignored data.local.yaml: data.yaml plus `path`, the
    dataset's absolute location on this machine, for training tools that
    resolve the splits from `path` (older YOLO versions resolve a missing one
    against the working directory). Returns its path."""
    from profannotate.core.dataset.yaml_handler import load_yaml, yaml_text

    root = Path(root).resolve()
    data = load_yaml(root)
    data["path"] = str(root)
    data.setdefault("train", f"{YOLO_IMAGES_SUBDIR}/train")
    data.setdefault("val", f"{YOLO_IMAGES_SUBDIR}/val")
    out = root / LOCAL_YAML
    atomic_write_text(
        out,
        "# Generated by Prof Annotate for training on this machine; not committed.\n"
        + yaml_text(data),
    )
    return out

