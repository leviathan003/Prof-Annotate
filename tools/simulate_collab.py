"""
tools/simulate_collab.py
Several annotators on one shared dataset, simulated against real git: random
label edits, progress marks, claims and syncs (with conflicts resolved at
random), then a check that everyone converged.

    python tools/simulate_collab.py                         # 3 annotators, 40 rounds, seed 1
    python tools/simulate_collab.py --annotators 4 --rounds 200 --seed 7
    python tools/simulate_collab.py --dataset /path/to/dataset --seeds 1-5

Invariants after a final sync on every clone:
  - identical label files and data.yaml;
  - the same folded progress state (status and claim of every image);
  - no conflict markers or broken label lines committed;
  - no lost marks: every event any annotator appended is in the merged logs.

Each sync is what the app's Sync runs: commit the dataset's files, pull
--rebase, push (a rejected push syncs again). The dataset defaults to the
committed test dataset (dataset/); only its labels and data.yaml are copied,
the images are linked, as on a real shared dataset.
"""

from __future__ import annotations

import argparse
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from profannotate.core.collab.claims import claim_next  # noqa: E402
from profannotate.core.collab.events import EV_STATUS, Event, EventLog  # noqa: E402
from profannotate.core.collab.precommit import check_label_files  # noqa: E402
from profannotate.core.collab.project import annotator_id, init_project, link_images  # noqa: E402
from profannotate.core.collab.scope import dataset_paths  # noqa: E402
from profannotate.core.dataset.loader import read_dataset_config  # noqa: E402
from profannotate.core.git.repo import GitError, GitRepo  # noqa: E402

STATUSES = ("done", "review", "skip", "needs_fix", "todo")
NAMES = ("Alice", "Bob", "Carol", "Dan", "Erin", "Frank")


@dataclass
class Annotator:
    name: str
    repo: GitRepo
    appended: list[Event] = field(default_factory=list)

    @property
    def email(self) -> str:
        return f"{self.name.lower()}@lab.org"

    @property
    def me(self) -> str:
        return annotator_id(self.name, self.email)

    @property
    def root(self) -> Path:
        return self.repo.root

    def log(self) -> EventLog:
        return EventLog(self.root, self.me)


@dataclass
class Stats:
    rounds: int = 0
    edits: int = 0
    marks: int = 0
    claims: int = 0
    syncs: int = 0
    conflicts: int = 0
    rejected_pushes: int = 0
    seconds: float = 0.0


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(cwd), *args], check=True, capture_output=True)


def _sync(a: Annotator, rng: random.Random, stats: Stats) -> None:
    """Commit, pull --rebase (resolving conflicts at random), push."""
    stats.syncs += 1
    for _attempt in range(10):
        paths = dataset_paths(a.repo.status())
        if paths:
            a.repo.commit(f"annotate ({a.name})", paths=paths, author=(a.name, a.email))
        res = a.repo.pull_rebase()
        while not res.ok:
            for path in res.conflicts:
                stats.conflicts += 1
                (a.repo.take_mine if rng.random() < 0.5 else a.repo.take_theirs)(path)
            res = a.repo.continue_operation()
        try:
            a.repo.push()
            return
        except GitError:
            stats.rejected_pushes += 1  # someone pushed meanwhile: sync again
    raise RuntimeError(f"{a.name} could not push after 10 tries")


def _edit_label(a: Annotator, rng: random.Random, k: int) -> None:
    labels = sorted((a.root / "labels").rglob("*.txt"))
    path = rng.choice(labels)
    lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    action = rng.random()
    if lines and action < 0.6:  # nudge one person's box
        i = rng.randrange(len(lines))
        parts = lines[i].split()
        j = rng.randint(1, 4)
        parts[j] = f"{min(0.99, max(0.01, float(parts[j]) + rng.uniform(-0.02, 0.02))):.6f}"
        lines[i] = " ".join(parts)
    elif lines and action < 0.75:  # remove one person
        lines.pop(rng.randrange(len(lines)))
    else:  # add one person (a box, keypoints absent)
        cx, cy = rng.uniform(0.2, 0.8), rng.uniform(0.2, 0.8)
        lines.append(" ".join(["0", f"{cx:.6f}", f"{cy:.6f}", "0.100000", "0.200000"] + ["0"] * (3 * k)))
    path.write_text("".join(ln + "\n" for ln in lines), encoding="utf-8")


def _keys(root: Path) -> list[str]:
    images = root / "images"
    return sorted(str(p.relative_to(images)).replace(os.sep, "/") for p in images.rglob("*.jpg"))


def simulate(
    annotators: int = 3,
    rounds: int = 40,
    seed: int = 1,
    dataset: Path | None = None,
    workdir: Path | None = None,
) -> Stats:
    """Run one simulation; raises AssertionError if an invariant fails."""
    rng = random.Random(seed)
    stats = Stats()
    t0 = time.perf_counter()
    dataset = Path(dataset or ROOT / "dataset").resolve()
    work = Path(workdir or tempfile.mkdtemp(prefix="pa-collab-sim-"))
    env_keep = {k: os.environ.get(k) for k in ("GIT_CONFIG_GLOBAL", "GIT_CONFIG_NOSYSTEM", "GIT_TERMINAL_PROMPT")}
    cfg = work / "gitconfig"
    cfg.write_text("[init]\n\tdefaultBranch = main\n[commit]\n\tgpgsign = false\n", encoding="utf-8")
    os.environ.update(GIT_CONFIG_GLOBAL=str(cfg), GIT_CONFIG_NOSYSTEM="1", GIT_TERMINAL_PROMPT="0")
    try:
        remote = work / "remote.git"
        subprocess.run(["git", "init", "--bare", "-q", "--initial-branch=main", str(remote)], check=True)
        people: list[Annotator] = []
        for i in range(annotators):
            dest = work / NAMES[i % len(NAMES)].lower()
            subprocess.run(["git", "clone", "-q", str(remote), str(dest)], check=True, capture_output=True)
            ann = Annotator(NAMES[i % len(NAMES)], GitRepo(dest))
            ann.repo.identity = (ann.name, ann.email)  # as the app does: commits and rebases
            people.append(ann)
        first = people[0]
        shutil.copytree(dataset / "labels", first.root / "labels")
        shutil.copy2(dataset / "data.yaml", first.root / "data.yaml")
        init_project(first.root)
        link_images(first.root, dataset / "images")
        _sync(first, rng, stats)
        for a in people[1:]:
            link_images(a.root, dataset / "images")
            _sync(a, rng, stats)
        k = read_dataset_config(first.root).keypoint_count or 0
        keys = _keys(first.root)

        for _ in range(rounds):
            stats.rounds += 1
            a = rng.choice(people)
            roll = rng.random()
            if roll < 0.4:
                _edit_label(a, rng, k)
                stats.edits += 1
            elif roll < 0.65:
                ev = Event(0.0, rng.choice(keys), EV_STATUS, rng.choice(STATUSES))
                a.appended += a.log().append([ev])
                stats.marks += 1
            elif roll < 0.75:
                a.appended += a.log().append(claim_next(a.log().replay(), keys, a.me, rng.randint(1, 3)))
                stats.claims += 1
            elif roll < 0.85 and len(people) > 1:
                # Interleaved: `a` pulls, someone else syncs, then `a` pushes
                # (rejected: it syncs again).
                b = rng.choice([p for p in people if p is not a])
                _edit_label(a, rng, k)
                paths = dataset_paths(a.repo.status())
                if paths:
                    a.repo.commit(f"annotate ({a.name})", paths=paths, author=(a.name, a.email))
                res = a.repo.pull_rebase()
                while not res.ok:
                    for path in res.conflicts:
                        stats.conflicts += 1
                        (a.repo.take_mine if rng.random() < 0.5 else a.repo.take_theirs)(path)
                    res = a.repo.continue_operation()
                _edit_label(b, rng, k)
                _sync(b, rng, stats)
                try:
                    a.repo.push()  # behind the remote now: refused
                except GitError:
                    stats.rejected_pushes += 1
                _sync(a, rng, stats)
            else:
                _sync(a, rng, stats)

        for _ in range(2):  # until quiet
            for a in people:
                _sync(a, rng, stats)
        _check(people, keys, k)
    finally:
        for name, value in env_keep.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        if workdir is None:
            shutil.rmtree(work, ignore_errors=True)
    stats.seconds = round(time.perf_counter() - t0, 2)
    return stats


def _tree(root: Path) -> dict[str, str]:
    return {
        str(p.relative_to(root)): p.read_text(encoding="utf-8") for p in sorted((root / "labels").rglob("*.txt"))
    }


def _check(people: list[Annotator], keys: list[str], k: int) -> None:
    first = people[0]
    want_tree, want_yaml = _tree(first.root), (first.root / "data.yaml").read_text()
    want_state = first.log().replay()
    for a in people:
        assert _tree(a.root) == want_tree, f"{a.name}'s labels differ from {first.name}'s"
        assert (a.root / "data.yaml").read_text() == want_yaml, f"{a.name}'s data.yaml differs"
        st = a.log().replay()
        for key in keys:
            assert st.status_of(key) == want_state.status_of(key), (a.name, key)
            assert st.claimed_by(key) == want_state.claimed_by(key), (a.name, key)
        problems = check_label_files(list((a.root / "labels").rglob("*.txt")), k)
        assert problems == {}, f"{a.name}: broken labels committed: {list(problems)[:3]}"
        logs = a.root / ".profannotate" / "log"
        merged = "".join(p.read_text(encoding="utf-8") for p in sorted(logs.glob("*.jsonl")))
        for b in people:
            for ev in b.appended:
                assert ev.to_json() in merged, f"{b.name}'s event lost on {a.name}'s clone: {ev}"


def _seeds(text: str) -> list[int]:
    if "-" in text:
        lo, hi = text.split("-", 1)
        return list(range(int(lo), int(hi) + 1))
    return [int(s) for s in text.split(",")]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--annotators", type=int, default=3)
    ap.add_argument("--rounds", type=int, default=40)
    ap.add_argument("--seeds", default="1", help="e.g. 1, 1,2,3 or 1-5")
    ap.add_argument("--dataset", type=Path, help="a YOLO dataset (default: dataset/)")
    args = ap.parse_args()
    for seed in _seeds(args.seeds):
        s = simulate(args.annotators, args.rounds, seed, args.dataset)
        print(
            f"seed {seed}: OK  {s.rounds} rounds, {s.edits} edits, {s.marks} marks, {s.claims} claims, "
            f"{s.syncs} syncs, {s.conflicts} conflicts resolved, {s.rejected_pushes} rejected pushes, "
            f"{s.seconds} s"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
