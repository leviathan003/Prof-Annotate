"""Images manifest (plan 3.1): quickhash, write/read, verify a linked folder."""

from __future__ import annotations

import hashlib
from pathlib import Path

from profannotate.core.collab import manifest as M


def _tree(base: Path, files: dict[str, bytes]) -> Path:
    for rel, data in files.items():
        p = base / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    return base


def test_quickhash_small_and_large(tmp_path: Path) -> None:
    small = tmp_path / "s.jpg"
    small.write_bytes(b"abc")
    assert M.quickhash(small) == hashlib.sha1(b"3" + b"abc").hexdigest()

    big = tmp_path / "b.jpg"
    body = bytes(range(256)) * 2000  # 512 000 bytes
    big.write_bytes(body)
    want = hashlib.sha1(
        str(len(body)).encode() + body[: M.QUICK_BYTES] + body[-M.QUICK_BYTES :]
    ).hexdigest()
    assert M.quickhash(big) == want
    # The middle is not hashed: a change there keeps the hash (by design).
    changed = bytearray(body)
    changed[len(body) // 2] ^= 0xFF
    big.write_bytes(bytes(changed))
    assert M.quickhash(big) == want


def test_scan_and_build_and_roundtrip(tmp_path: Path) -> None:
    images = _tree(
        tmp_path / "images",
        {"train/b.jpg": b"bb", "train/a.PNG": b"a", "val/c.jpg": b"ccc", "train/notes.txt": b"x"},
    )
    found = M.scan_images(images)
    assert [r for r, _, _ in found] == ["train/a.PNG", "train/b.jpg", "val/c.jpg"]
    calls: list[tuple[int, int]] = []
    entries = M.build_manifest(images, progress=lambda d, t: calls.append((d, t)))
    assert calls[-1] == (3, 3)
    assert [(e.relpath, e.size) for e in entries] == [
        ("train/a.PNG", 1),
        ("train/b.jpg", 2),
        ("val/c.jpg", 3),
    ]
    root = tmp_path / "ds"
    path = M.write_manifest(root, reversed(entries))
    text = path.read_text()
    assert text.startswith(M.HEADER + "\n")
    assert text.splitlines()[1].startswith("train/a.PNG\t1\t")
    assert M.read_manifest(root) == entries


def test_build_stops(tmp_path: Path) -> None:
    images = _tree(tmp_path / "images", {f"train/{i}.jpg": b"x" for i in range(5)})
    assert M.build_manifest(images, stop=lambda: True) == []


def test_read_manifest_missing_and_malformed(tmp_path: Path) -> None:
    assert M.read_manifest(tmp_path) is None
    p = M.manifest_path(tmp_path)
    p.parent.mkdir(parents=True)
    p.write_text("# header\nok.jpg\t3\tabc\nbroken line\nbad.jpg\tx\tabc\n\n")
    assert M.read_manifest(tmp_path) == [M.ManifestEntry("ok.jpg", 3, "abc")]


def test_verify_reports_missing_changed_extra(tmp_path: Path) -> None:
    files = {f"train/{i}.jpg": bytes([i]) * (10 + i) for i in range(6)}
    images = _tree(tmp_path / "images", files)
    entries = M.build_manifest(images)

    ok = M.verify_images(images, entries)
    assert ok.ok and ok.hashed == 6 and ok.total == 6
    assert "all present" in ok.summary()

    (images / "train" / "0.jpg").unlink()  # missing
    (images / "train" / "1.jpg").write_bytes(b"z" * 99)  # size changed
    (images / "train" / "2.jpg").write_bytes(b"q" * 12)  # same size, new content
    (images / "train" / "new.jpg").write_bytes(b"n")  # extra
    rep = M.verify_images(images, entries, full=True)
    assert rep.missing == ["train/0.jpg"]
    assert rep.size_mismatch == ["train/1.jpg"]
    assert rep.hash_mismatch == ["train/2.jpg"]
    assert rep.extra == ["train/new.jpg"]
    assert not rep.ok
    assert rep.summary() == "6 images: 1 missing, 2 changed, 1 not in the manifest"


def test_verify_samples_hashes(tmp_path: Path) -> None:
    images = _tree(tmp_path / "images", {f"train/{i:03d}.jpg": b"x" * 5 for i in range(50)})
    entries = M.build_manifest(images)
    rep = M.verify_images(images, entries, sample=10)
    assert rep.hashed == 10 and rep.ok
    again = M.verify_images(images, entries, sample=10)
    assert again.hashed == 10  # deterministic sample
    full = M.verify_images(images, entries, sample=10, full=True)
    assert full.hashed == 50


def test_extra_images_alone_are_ok(tmp_path: Path) -> None:
    images = _tree(tmp_path / "images", {"train/a.jpg": b"a"})
    entries = M.build_manifest(images)
    (images / "train" / "b.jpg").write_bytes(b"b")
    rep = M.verify_images(images, entries)
    assert rep.ok and rep.extra == ["train/b.jpg"]
