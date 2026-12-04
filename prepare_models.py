"""Verify or restore the exact three local V7 models; no network or robot access."""
from pathlib import Path
import hashlib
import json
import os
import shutil
import sys
import zipfile

ROOT = Path(__file__).resolve().parent

def valid(path, spec):
    if not path.is_file() or path.stat().st_size != spec["bytes"]:
        return False
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == spec["sha256"]

def main():
    errors = []
    for spec in json.loads((ROOT / "models_manifest.json").read_text(encoding="utf-8")):
        dst = ROOT / spec["path"]
        if valid(dst, spec):
            print("OK:", spec["path"])
            continue
        archive = ROOT / spec["archive"]
        legacy = ROOT / spec["legacy_path"]
        temp = dst.with_suffix(dst.suffix + ".partial")
        try:
            dst.parent.mkdir(parents=True, exist_ok=True)
            if legacy != dst and valid(legacy, spec):
                shutil.copyfile(legacy, temp)
            elif archive.is_file():
                with zipfile.ZipFile(archive) as z:
                    item = z.getinfo(spec["path"])
                    if item.file_size != spec["bytes"]:
                        raise ValueError("wrong model size")
                    with z.open(item) as inp, temp.open("wb") as out:
                        shutil.copyfileobj(inp, out)
            else:
                raise FileNotFoundError(f"place {spec['archive']} beside setup_once.bat")
            if not valid(temp, spec):
                raise ValueError("SHA-256 mismatch")
            os.replace(temp, dst)
            print("Restored:", spec["path"])
        except (OSError, ValueError, KeyError, zipfile.BadZipFile) as exc:
            errors.append(f"{spec['path']}: {exc}")
        finally:
            temp.unlink(missing_ok=True)
    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
