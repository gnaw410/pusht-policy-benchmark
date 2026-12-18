"""Download pinned official public assets, with resumable verified range chunks."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import time
from urllib.request import Request, urlopen
from http.client import IncompleteRead

ROOT = Path(__file__).resolve().parent
SOURCES = [
    ("models/smolvla_base", "models", "lerobot/smolvla_base", "5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6"),
    ("models/backbone", "models", "HuggingFaceTB/SmolVLM2-500M-Video-Instruct", "4cde9d208e19519c36917aa170fffc7e381aa0ad"),
    ("data/so100", "datasets", "lerobot/svla_so100_pickplace", "728583b5eaf9e739a7f119e2def466fa1d552402"),
]


def read_url(url: str, headers: dict | None = None) -> bytes:
    for attempt in range(6):
        try:
            with urlopen(Request(url, headers=headers or {}), timeout=50) as response:
                return response.read()
        except (OSError, IncompleteRead) as exc:
            print(f"Retry {attempt + 1}: {url.split('?')[0]}: {exc}", flush=True)
            if attempt == 5:
                raise
            time.sleep(2)
    raise RuntimeError("Unreachable")


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def download_file(url: str, target: Path, size: int, sha: str | None) -> dict:
    target.parent.mkdir(parents=True, exist_ok=True)
    valid = target.exists() and target.stat().st_size == size
    if valid and sha:
        valid = digest(target) == sha
    if not valid:
        if size < 8 * 1024 * 1024:
            data = read_url(url)
            if len(data) != size:
                raise ValueError(f"Truncated {target}")
            target.write_bytes(data)
        else:
            chunk_size = 8 * 1024 * 1024
            parts = target.parent / (target.name + ".parts")
            parts.mkdir(exist_ok=True)
            count = (size + chunk_size - 1) // chunk_size

            def fetch(index: int) -> None:
                start, end = index * chunk_size, min((index + 1) * chunk_size, size) - 1
                part = parts / f"{index:04d}.bin"
                if part.exists() and part.stat().st_size == end - start + 1:
                    return
                for attempt in range(6):
                    try:
                        req = Request(url + f"?download=true&part={index}&attempt={attempt}", headers={"Range": f"bytes={start}-{end}"})
                        with urlopen(req, timeout=50) as response:
                            expected_range = f"bytes {start}-{end}/{size}"
                            if response.status != 206 or response.headers.get("Content-Range") != expected_range:
                                raise ValueError("Incorrect content range")
                            data = response.read()
                        if len(data) != end - start + 1:
                            raise ValueError("Truncated chunk")
                        part.write_bytes(data)
                        return
                    except (OSError, ValueError, IncompleteRead) as exc:
                        print(f"{target.name} part {index} retry {attempt + 1}: {exc}", flush=True)
                        if attempt == 5:
                            raise
                        time.sleep(2)

            with ThreadPoolExecutor(max_workers=6) as pool:
                futures = [pool.submit(fetch, i) for i in range(count)]
                for n, future in enumerate(as_completed(futures), 1):
                    future.result()
                    if n % 10 == 0 or n == count:
                        print(f"{target}: {n}/{count} chunks", flush=True)
            with target.open("wb") as stream:
                for i in range(count):
                    stream.write((parts / f"{i:04d}.bin").read_bytes())
    actual_sha = digest(target)
    if target.stat().st_size != size or (sha and actual_sha != sha):
        raise ValueError(f"Integrity check failed: {target}")
    print(f"Verified {target.name}: {size} bytes", flush=True)
    return {"bytes": size, "sha256": actual_sha, "url": url}


def main() -> None:
    for folder, kind, repo, revision in SOURCES:
        destination = ROOT / folder
        destination.mkdir(parents=True, exist_ok=True)
        api = f"https://huggingface.co/api/{kind}/{repo}/revision/{revision}?blobs=true"
        metadata = json.loads(read_url(api))
        manifest = {"repo_id": repo, "revision": revision, "files": {}}
        for item in metadata["siblings"]:
            name = item["rfilename"]
            if name.startswith(".") or name.endswith((".gif", ".ipynb")) or "/" in name and kind == "models":
                continue
            if folder.endswith("backbone") and name.endswith(".safetensors"):
                continue
            prefix = "datasets/" if kind == "datasets" else ""
            url = f"https://huggingface.co/{prefix}{repo}/resolve/{revision}/{name}"
            manifest["files"][name] = download_file(url, destination / name, item["size"], item.get("lfs", {}).get("sha256"))
            (destination / "source.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(f"Complete: {repo}", flush=True)


if __name__ == "__main__":
    main()
