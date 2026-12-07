"""Resumable range downloader for the pinned public safetensors checkpoint."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import hashlib
import json
import struct
import time
from urllib.request import Request, urlopen
from http.client import IncompleteRead

from download_model import REPO, REVISION, MODEL_SHA256


def main() -> None:
    root = Path("models/diffusion_pusht")
    root.mkdir(parents=True, exist_ok=True)
    for name in ("config.json", "README.md"):
        destination = root / name
        if not destination.exists():
            with urlopen(f"https://huggingface.co/{REPO}/resolve/{REVISION}/{name}", timeout=30) as response:
                destination.write_bytes(response.read())
    target = root / "model.safetensors"
    if target.exists():
        with target.open("rb") as handle:
            if hashlib.file_digest(handle, "sha256").hexdigest() == MODEL_SHA256:
                print("Pinned checkpoint already present and SHA256 verified", flush=True)
                return
    parts = root / "parts"
    parts.mkdir(exist_ok=True)
    total = 1050862408
    size = 8 * 1024 * 1024
    url = f"https://huggingface.co/{REPO}/resolve/{REVISION}/model.safetensors?download=true"
    legacy = root / "model.safetensors.partial"
    if legacy.exists():
        with legacy.open("rb") as source:
            for i in range(legacy.stat().st_size // size):
                path = parts / f"{i:04d}.bin"
                if not path.exists():
                    path.write_bytes(source.read(size))
                else:
                    source.seek(size, 1)

    def fetch(i: int) -> int:
        start, end = i * size, min((i + 1) * size, total) - 1
        path = parts / f"{i:04d}.bin"
        expected = end - start + 1
        if path.exists() and path.stat().st_size == expected:
            return i
        for attempt in range(5):
            try:
                request = Request(url + f"&part={i}&attempt={attempt}", headers={"Range": f"bytes={start}-{end}"})
                with urlopen(request, timeout=35) as response:
                    if response.status != 206 or response.headers.get("Content-Range") != f"bytes {start}-{end}/{total}":
                        raise ValueError("Incorrect content range")
                    data = response.read()
                if len(data) != expected:
                    raise ValueError(f"Truncated chunk {i}")
                path.write_bytes(data)
                return i
            except (OSError, ValueError, IncompleteRead) as exc:
                print(f"chunk {i} retry {attempt+1}: {exc}", flush=True)
                time.sleep(2)
        raise RuntimeError(f"Failed chunk {i}")

    count = (total + size - 1) // size
    with ThreadPoolExecutor(max_workers=6) as executor:
        tasks = [executor.submit(fetch, i) for i in range(count)]
        for n, task in enumerate(as_completed(tasks), 1):
            task.result()
            if n % 10 == 0 or n == count:
                print(f"Downloaded {n}/{count} chunks", flush=True)
    with target.open("wb") as handle:
        for i in range(count):
            handle.write((parts / f"{i:04d}.bin").read_bytes())
    from safetensors import safe_open
    with safe_open(target, framework="pt") as handle:
        print("Validated tensor keys:", len(list(handle.keys())), flush=True)
    manifest = {"repo_id": REPO, "revision": REVISION, "files": {}}
    for name in ["config.json", "model.safetensors", "README.md"]:
        path = root / name
        with path.open("rb") as handle:
            sha = hashlib.file_digest(handle, "sha256").hexdigest()
        if name == "model.safetensors" and sha != MODEL_SHA256:
            raise ValueError("Checkpoint SHA256 differs from official Hugging Face LFS metadata")
        manifest["files"][name] = {"bytes": path.stat().st_size, "sha256": sha}
    (root / "source.json").write_text(json.dumps(manifest, indent=2))
    print("Complete", manifest["files"]["model.safetensors"], flush=True)


if __name__ == "__main__":
    main()
