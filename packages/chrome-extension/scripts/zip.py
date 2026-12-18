#!/usr/bin/env python3
"""Write a zip of an unpacked extension directory. Local only."""
import sys
import zipfile
from pathlib import Path

root = Path(sys.argv[1])
dest = Path(sys.argv[2])
with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for path in sorted(root.rglob("*")):
        if path.is_file():
            zf.write(path, path.relative_to(root).as_posix())
print(dest)
