"""
tools/check_exe_resources.py
Release check for the Windows exe (plan 4.3): Explorer and the taskbar show
the icon only if the PE file carries icon resources (RT_ICON + RT_GROUP_ICON,
from Nuitka's --windows-icon-from-ico), and the file's Properties need the
version resource (RT_VERSION, from --windows-product-name and friends).

Standard library only (CI and the dev box have no pefile):

    python tools/check_exe_resources.py ProfAnnotate-windows-x64.exe [--product "Prof Annotate"]

Exit status 0 when everything is there, 1 with the reasons otherwise.
"""

from __future__ import annotations

import argparse
import struct
import sys
from pathlib import Path

RT_ICON, RT_GROUP_ICON, RT_VERSION = 3, 14, 16
_RESOURCE_DIR = 2  # index of the resource table in the optional header's data directories


class NotAPE(ValueError):
    pass


def resource_types(data: bytes) -> set[int]:
    """The numeric resource type ids at the root of the PE's resource tree."""
    if data[:2] != b"MZ" or len(data) < 0x40:
        raise NotAPE("no MZ header")
    pe = struct.unpack_from("<I", data, 0x3C)[0]
    if data[pe : pe + 4] != b"PE\0\0":
        raise NotAPE("no PE signature")
    coff = pe + 4
    n_sections = struct.unpack_from("<H", data, coff + 2)[0]
    opt_size = struct.unpack_from("<H", data, coff + 16)[0]
    opt = coff + 20
    magic = struct.unpack_from("<H", data, opt)[0]
    if magic == 0x10B:  # PE32
        n_dirs_at, dirs_at = opt + 92, opt + 96
    elif magic == 0x20B:  # PE32+
        n_dirs_at, dirs_at = opt + 108, opt + 112
    else:
        raise NotAPE(f"unknown optional header magic {magic:#x}")
    n_dirs = struct.unpack_from("<I", data, n_dirs_at)[0]
    if n_dirs <= _RESOURCE_DIR:
        return set()
    rsrc_rva, rsrc_size = struct.unpack_from("<II", data, dirs_at + 8 * _RESOURCE_DIR)
    if not rsrc_rva or not rsrc_size:
        return set()
    sections = opt + opt_size
    for i in range(n_sections):
        s = sections + 40 * i
        vsize, vaddr, raw_size, raw_ptr = struct.unpack_from("<IIII", data, s + 8)
        if vaddr <= rsrc_rva < vaddr + max(vsize, raw_size):
            root = raw_ptr + (rsrc_rva - vaddr)
            break
    else:
        raise NotAPE("resource table outside every section")
    n_named, n_ids = struct.unpack_from("<HH", data, root + 12)
    types: set[int] = set()
    for k in range(n_named + n_ids):
        name, _offset = struct.unpack_from("<II", data, root + 16 + 8 * k)
        if not name & 0x80000000:  # named entries carry a string, not an id
            types.add(name)
    return types


def problems(path: Path, product: str = "") -> list[str]:
    data = path.read_bytes()
    try:
        types = resource_types(data)
    except (NotAPE, struct.error) as exc:
        return [f"{path.name} is not a Windows executable ({exc})"]
    out = []
    if RT_GROUP_ICON not in types or RT_ICON not in types:
        out.append("no icon resource (RT_ICON / RT_GROUP_ICON): Explorer would show a generic icon")
    if RT_VERSION not in types:
        out.append("no version resource (RT_VERSION): Properties > Details would be empty")
    elif product and product.encode("utf-16-le") not in data:
        out.append(f"the version resource does not name the product {product!r}")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("exe", type=Path)
    ap.add_argument("--product", default="", help="product name the version resource must carry")
    args = ap.parse_args(argv)
    found = problems(args.exe, args.product)
    for p in found:
        print(f"::error::{args.exe.name}: {p}")
    if not found:
        print(f"{args.exe.name}: icon and version resources present")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
