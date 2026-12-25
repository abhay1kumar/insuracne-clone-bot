"""Build a clean zip for Azure App Service: only what the server needs.

Left out on purpose: .env (your keys - set them in Azure as Application settings instead),
.env.example, tests, local call records (data/runtime), caches and this deploy folder.

    python deploy/make_zip.py          ->  deploy/app.zip
"""
from __future__ import annotations

import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "deploy" / "app.zip"

INCLUDE = ["app", "static", "data/fake_db.json", "requirements.txt", "cli.py"]
SKIP_DIRS = {"__pycache__", ".pytest_cache", "runtime"}
SKIP_NAMES = {".env", ".env.example"}


def files():
    for item in INCLUDE:
        path = ROOT / item
        if path.is_file():
            yield path
            continue
        for f in sorted(path.rglob("*")):
            rel = f.relative_to(ROOT)
            if f.is_file() and not SKIP_DIRS & set(rel.parts) and f.name not in SKIP_NAMES and f.suffix != ".pyc":
                yield f


def main() -> None:
    OUT.unlink(missing_ok=True)
    count = 0
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files():
            z.write(f, f.relative_to(ROOT).as_posix())
            count += 1
    print(f"{OUT}  ({count} files, {OUT.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
