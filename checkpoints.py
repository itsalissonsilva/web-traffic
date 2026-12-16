"""Download the two fixed forecasting checkpoints into a caller-supplied cache."""
import argparse
import hashlib
from pathlib import Path
import shutil
from urllib.request import urlopen


CHECKPOINTS = {
    "Chronos-2": (
        "amazon/chronos-2",
        "29ec3766d36d6f73f0696f85560a422f50e8498c",
        "ddcda3c7508bf2528087723e98a20707cc04b7f370ae275a9fd88078ddba4f42",
    ),
    "TimesFM 2.5": (
        "google/timesfm-2.5-200m-pytorch",
        "1d952420fba87f3c6dee4f240de0f1a0fbc790e3",
        "2f776efe6245e42b24bc4153ffdf61810140210e4bd3b01fb21f7aa779ab6ce8",
    ),
}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def download(name, cache):
    repo, revision, expected = CHECKPOINTS[name]
    directory = cache / repo
    directory.mkdir(parents=True, exist_ok=True)
    for filename in ["config.json", "model.safetensors"]:
        path = directory / filename
        if filename == "model.safetensors" and path.exists() and digest(path) == expected:
            continue
        print(f"Downloading {repo}/{filename}", flush=True)
        url = f"https://huggingface.co/{repo}/resolve/{revision}/{filename}"
        part = path.with_suffix(".partial")
        with urlopen(url, timeout=120) as source, part.open("wb") as target:
            shutil.copyfileobj(source, target, length=1024 * 1024)
        if filename == "model.safetensors" and digest(part) != expected:
            raise ValueError(f"Checksum mismatch for {repo}")
        part.replace(path)
    print(f"Verified {repo}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--model", choices=CHECKPOINTS)
    args = parser.parse_args()
    for name in ([args.model] if args.model else CHECKPOINTS):
        download(name, args.cache)
