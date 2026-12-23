"""Acquire seven revision-pinned public releases, or validate a local cache."""
import hashlib
import json
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

MANIFEST = Path(__file__).with_name("sources.json")


def validate(path: Path, source: dict) -> None:
    if path.stat().st_size == source["size"]:
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() == source["sha256"]:
                return
    raise ValueError(f"Checksum mismatch for {path}. Check the revision before replacing this file.")


def fetch(source: dict, path: Path) -> None:
    """Verify before moving into place. Do not retain interrupted downloads."""
    req = Request(source["url"], headers={"User-Agent": "when-judges-agree/1.0"})
    with TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / "incoming"
        for attempt in range(3):
            try:
                with urlopen(req, timeout=180) as response, staged.open("wb") as stream:
                    for chunk in iter(lambda: response.read(1024 * 1024), b""):
                        stream.write(chunk)
                        if stream.tell() > source["size"]:
                            raise ValueError(f"Unexpected size for {path.name}")
                validate(staged, source)
                staged.replace(path)
                return
            except (URLError, TimeoutError, ConnectionError) as exc:
                permanent = isinstance(exc, HTTPError) and exc.code not in (429, 500, 502, 503, 504)
                if permanent or attempt == 2:
                    raise OSError(f"Failed to download {source['url']}: {exc}") from exc
                time.sleep(2 ** attempt)


def ensure_inputs(inputs: Path, download: bool = False) -> None:
    """Never overwrite a cached file if it differs from the pinned snapshot."""
    if download:
        inputs.mkdir(parents=True, exist_ok=True)
    for source in json.loads(MANIFEST.read_text(encoding="utf-8")):
        path = inputs / source["filename"]
        if path.is_file():
            validate(path, source)
        elif download:
            print(f"Fetching {path.name} ...", flush=True)
            fetch(source, path)
        else:
            raise FileNotFoundError(f"Missing {path}. Run the fetch step or pass --inputs DIR.")
        print(f"Verified {path.name}", flush=True)
