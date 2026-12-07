"""Download a pinned public checkpoint without executing repository code."""
import argparse
import hashlib
import json
from pathlib import Path
import urllib.request
import time

REPO = "lerobot/diffusion_pusht"
REVISION = "84a7c23178445c6bbf7e1a884ff497017910f653"
MODEL_SHA256 = "995d14d35db57d95c35ad9704c3d79c8612b7bc45f3877e5c46c2cdc516856a8"


def download(destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    manifest = {"repo_id": REPO, "revision": REVISION, "files": {}}
    for name in ("config.json", "model.safetensors", "README.md"):
        path = destination / name
        url = f"https://huggingface.co/{REPO}/resolve/{REVISION}/{name}"
        if name == "model.safetensors" and path.exists():
            from safetensors import safe_open
            try:
                with safe_open(path, framework="pt"):
                    pass
            except Exception:
                path.replace(path.with_suffix(path.suffix + ".partial"))
        if not path.exists():
            partial = path.with_suffix(path.suffix + ".partial")
            print(f"Downloading {name}", flush=True)
            for attempt in range(8):
                offset = partial.stat().st_size if partial.exists() else 0
                request = urllib.request.Request(url + "?download=true", headers={"Range": f"bytes={offset}-"})
                try:
                    with urllib.request.urlopen(request, timeout=60) as source:
                        append = source.status == 206
                        expected = int(source.headers["Content-Range"].split("/")[-1]) if append else int(source.headers["Content-Length"])
                        with partial.open("ab" if append else "wb") as target:
                            while block := source.read(2 * 1024 * 1024):
                                target.write(block)
                        actual = partial.stat().st_size
                        print(f"{name}: {actual}/{expected} bytes", flush=True)
                        if actual == expected:
                            break
                except (OSError, ValueError) as exc:
                    print(f"Attempt {attempt + 1}: {exc}", flush=True)
                time.sleep(min(2 ** attempt, 10))
            else:
                raise RuntimeError(f"Incomplete download: {partial}")
            partial.replace(path)
        with path.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        if name == "model.safetensors" and digest != MODEL_SHA256:
            raise ValueError("Checkpoint SHA256 does not match the pinned official artifact")
        manifest["files"][name] = {"sha256": digest, "bytes": path.stat().st_size}
        print(name, path.stat().st_size, digest, flush=True)
    (destination / "source.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("models/diffusion_pusht"))
    download(parser.parse_args().output)
