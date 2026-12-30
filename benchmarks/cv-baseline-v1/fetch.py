"""Fetch selected sequences from the public, pinned SoccerNet validation archive."""
import argparse
import io
import re
import shutil
import time
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

REVISION = "3cc710eb6d53a23350a3d2863311c1c0a2e645d7"
URL = f"https://huggingface.co/datasets/SoccerNet/SN-GSR-2024/resolve/{REVISION}/valid.zip"
SIZE = 11169497921
CLIP = re.compile(r"SNGS-\d{3}")


class RemoteArchive(io.RawIOBase):
    def __init__(self):
        self.position = 0
        self.start = -1
        self.buffer = b""

    def seekable(self):
        return True

    def seek(self, offset, whence=0):
        base = (0, self.position, SIZE)[whence]
        self.position = base + offset
        return self.position

    def tell(self):
        return self.position

    def read(self, size=-1):
        end = SIZE if size < 0 else min(self.position + size, SIZE)
        if end <= self.position:
            return b""
        start = self.position
        if self.start < 0 or not (self.start <= start and end <= self.start + len(self.buffer)):
            last = min(max(end, start + 16 * 1024**2), SIZE) - 1
            # Distinct cache keys are necessary for successive byte ranges.
            request = urllib.request.Request(
                f"{URL}?range_offset={start}", headers={"Range": f"bytes={start}-{last}"}
            )
            for attempt in range(4):
                try:
                    with urllib.request.urlopen(request, timeout=60) as response:
                        if response.status != 206 or response.headers["Content-Range"] != f"bytes {start}-{last}/{SIZE}":
                            raise OSError("SoccerNet server did not return the requested archive range")
                        data = response.read(last - start + 2)
                        if len(data) != last - start + 1:
                            raise OSError("Truncated archive range")
                        self.start, self.buffer = start, data
                    break
                except OSError:
                    if attempt == 3:
                        raise
                    time.sleep(2 ** attempt)
        self.position = end
        return self.buffer[start - self.start:end - self.start]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--clips", nargs="+", default=[])
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--labels-only", action="store_true")
    parser.add_argument("--archive", type=Path, help="Optional locally downloaded official valid.zip")
    args = parser.parse_args()
    with zipfile.ZipFile(args.archive if args.archive else RemoteArchive()) as archive:
        files = {}
        for entry in archive.infolist():
            parts = PurePosixPath(entry.filename).parts
            if not entry.is_dir() and parts and CLIP.fullmatch(parts[0]):
                files.setdefault(parts[0], []).append(entry)
        if not args.clips and not args.all:
            print(" ".join(sorted(files)))
            return
        for clip in args.clips if not args.all else sorted(files):
            print(clip, flush=True)
            for entry in sorted(files[clip], key=lambda item: item.header_offset):
                parts = PurePosixPath(entry.filename).parts
                if any(part in {".", ".."} or ":" in part or "\\" in part for part in parts):
                    raise ValueError(f"Unsafe ZIP member {entry.filename}")
                if args.labels_only and parts[-1] != "Labels-GameState.json":
                    continue
                target = args.destination.joinpath("valid", *parts)
                if target.is_file() and target.stat().st_size == entry.file_size:
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                partial = target.with_suffix(target.suffix + ".part")
                with archive.open(entry) as source, partial.open("wb") as dest:
                    shutil.copyfileobj(source, dest)
                partial.replace(target)


if __name__ == "__main__":
    main()
