#!/usr/bin/env python3
"""Extract two CARLA–Drift clips using HTTP byte ranges and verify ZIP CRCs."""

import argparse
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import io
from pathlib import Path
import re
import shutil
from urllib.request import Request, urlopen
from zipfile import ZipFile

BASE = "https://cmp.felk.cvut.cz/teso"
IMAGE_NAME = re.compile(r"(?P<drive>\d{3})/(?P<frame>\d+)_(?P<side>left|right_drift)\.jpg$")


class RangeZip(io.RawIOBase):
    """Seekable read-only view of an HTTP ZIP, with a small in-memory LRU."""

    block_size = 4 * 1024 * 1024

    def __init__(self, url):
        super().__init__()
        self.url = url
        with urlopen(Request(url, method="HEAD"), timeout=60) as response:
            self.size = int(response.headers["Content-Length"])
        self.position = 0
        self.cache = OrderedDict()

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=io.SEEK_SET):
        origins = {io.SEEK_SET: 0, io.SEEK_CUR: self.position, io.SEEK_END: self.size}
        position = origins[whence] + offset
        if position < 0:
            raise OSError("Negative ZIP offset")
        self.position = position
        return position

    def fetch(self, block_index):
        start = block_index * self.block_size
        end = min(start + self.block_size, self.size) - 1
        request = Request(self.url, headers={"Range": f"bytes={start}-{end}"})
        for attempt in range(3):
            try:
                with urlopen(request, timeout=60) as response:
                    expected = f"bytes {start}-{end}/{self.size}"
                    if response.status != 206 or response.headers["Content-Range"] != expected:
                        raise ValueError("Server did not honor the requested byte range. Use --archive.")
                    data = response.read(end - start + 2)
                if len(data) != end - start + 1:
                    raise OSError("Incomplete byte range")
                return data
            except OSError:
                if attempt == 2:
                    raise

    def read(self, size=-1):
        available = max(0, self.size - self.position)
        remaining = available if size is None or size < 0 else min(size, available)
        chunks = []
        while remaining:
            block_index, offset = divmod(self.position, self.block_size)
            if block_index not in self.cache:
                self.cache[block_index] = self.fetch(block_index)
            self.cache.move_to_end(block_index)
            if len(self.cache) > 16:
                self.cache.popitem(last=False)
            data = self.cache[block_index]
            count = min(remaining, len(data) - offset)
            chunks.append(data[offset : offset + count])
            self.position += count
            remaining -= count
        return b"".join(chunks)

    def prefetch(self, infos, workers):
        needed = set()
        for entry in infos:
            # ZIP local headers can have up to two 65,535-byte variable fields.
            first = entry.header_offset // self.block_size
            last = (entry.header_offset + entry.compress_size + 131100) // self.block_size
            needed.update(range(first, min(last + 1, (self.size - 1) // self.block_size + 1)))
        needed.difference_update(self.cache)
        indices = sorted(needed)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for index, block in zip(indices, pool.map(self.fetch, indices)):
                self.cache[index] = block


def find_images(archive, requested_drives, start, counts):
    by_drive = {}
    for info in archive.infolist():
        match = IMAGE_NAME.search(info.filename)
        if match:
            images = by_drive.setdefault(match["drive"], {})
            images[int(match["frame"]), match["side"]] = info
    drives = requested_drives or sorted(by_drive)[:2]
    if len(drives) != 2 or len(set(drives)) != 2:
        raise ValueError("Choose two different drives from the archive")
    for split, drive, count in zip(("dev", "test"), drives, counts):
        if drive not in by_drive:
            raise ValueError(f"Drive {drive} absent. Available drives: {', '.join(sorted(by_drive))}")
        selection = []
        for frame in range(start, start + count):
            for side in ("left", "right_drift"):
                entry = by_drive[drive].get((frame, side))
                if entry is None:
                    raise ValueError(f"Missing {drive}/{frame:03d}_{side}.jpg")
                selection.append((frame, side, entry))
        yield split, drive, sorted(selection, key=lambda item: item[2].header_offset)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--archive", default=f"{BASE}/carla_drift_7.zip",
                        help="URL or path to an existing image ZIP")
    parser.add_argument("--drifts", default=f"{BASE}/drifts.zip",
                        help="URL or path to the drift-label ZIP")
    parser.add_argument("--drives", nargs=2, help="Development and test drive IDs")
    parser.add_argument("--dev-frames", type=int, default=100)
    parser.add_argument("--test-frames", type=int, default=300)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if min(args.dev_frames, args.test_frames, args.workers) < 1 or args.start < 0:
        parser.error("Frame counts and workers must be positive, and start must be nonnegative")

    if args.drifts.startswith("https://"):
        with urlopen(args.drifts, timeout=60) as response:
            drifts_source = io.BytesIO(response.read())
    else:
        drifts_source = args.drifts

    remote = args.archive.startswith("https://")
    source = RangeZip(args.archive) if remote else args.archive
    with ZipFile(source) as archive, ZipFile(drifts_source) as drifts:
        counts = args.dev_frames, args.test_frames
        for split, drive, images in find_images(archive, args.drives, args.start, counts):
            print(f"{split}: drive {drive}, {len(images) // 2} stereo pairs", flush=True)
            destination = args.output / split
            destination.mkdir(parents=True, exist_ok=True)
            marker = destination / "drive.txt"
            if marker.is_file() and marker.read_text(encoding="ascii").strip() != drive:
                raise ValueError(f"{destination} already contains a different drive")
            if not marker.is_file() and any(destination.glob("*.jpg")):
                raise ValueError(f"{destination} has images whose drive cannot be verified")
            marker.write_text(f"{drive}\n", encoding="ascii")
            batches = range(0, len(images), 40)
            for begin in batches:
                batch = images[begin : begin + 40]
                pending = [
                    (entry, destination / f"{frame:03d}_{side}.jpg")
                    for frame, side, entry in batch
                    if not (destination / f"{frame:03d}_{side}.jpg").is_file()
                ]
                if remote and pending:
                    source.prefetch([entry for entry, _ in pending], args.workers)
                for entry, target in pending:
                    partial = target.with_suffix(".part")
                    with archive.open(entry) as compressed, partial.open("wb") as output:
                        shutil.copyfileobj(compressed, output)
                    partial.replace(target)
                print(f"  {min(begin + 40, len(images))}/{len(images)} images ready", flush=True)
            (destination / "drift.txt").write_bytes(drifts.read(f"drifts/{drive}.txt"))


if __name__ == "__main__":
    main()
