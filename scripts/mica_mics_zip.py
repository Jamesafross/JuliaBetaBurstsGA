#!/usr/bin/env python3
"""Take the connectivity matrices out of a MICA-MICs micapipe zip on OSF,
without downloading the whole archive.

Called by scripts/download_mica_mics.jl (you don't normally run it yourself).
Needs only the Python standard library and numpy.

MICA-MICs keeps its micapipe output in large zips on OSF
(MICs/derivatives/micapipe/micapipe_MICs_v1.0.zip, ..._v1.1.zip). A zip
lists its contents at its end, so this script reads that list with HTTP range
requests, then fetches only the few kilobytes of each matrix it needs. If
the server doesn't allow range requests, it says so and, with --whole,
downloads the whole zip instead.

For each participant it writes, in OUT_DIR/sub-<id>/:
    sub-<id>_atlas-<PARC>_desc-sc.txt          structural connectivity
    sub-<id>_atlas-<PARC>_desc-edgeLength.txt  tract lengths (mm)
    sub-<id>_atlas-<PARC>_desc-fc.txt          resting-state fMRI FC
as plain matrices, whether the zip holds micapipe 0.1 text files
(..._atlas-schaefer100_desc-sc.txt) or micapipe 0.2 GIFTI files
(..._atlas-schaefer-100_desc-..._full-connectome.shape.gii, ..._desc-FC.shape.gii).

Examples:
    python scripts/mica_mics_zip.py --list URL [URL ...]
    python scripts/mica_mics_zip.py --parcellation schaefer100 --out data/mica_mics/extracted URL [URL ...]

With several URLs (the zip versions), the first that has all three matrices
for the parcellation is used, preferring text files.
"""

import argparse
import base64
import io
import os
import re
import sys
import urllib.request
import xml.etree.ElementTree as ElementTree
import zipfile
import zlib

import numpy as np

BLOCK = 1 << 20     # bytes fetched per range request (1 MB)


class RangeFile(io.RawIOBase):
    """A read-only, seekable file over HTTP, fetched in 1 MB blocks with Range
    requests, so zipfile can read a remote archive's directory and members."""

    def __init__(self, url):
        self.url = url
        self.position = 0
        self.blocks = {}
        first = self._request(0, 0)
        if first.status != 206:
            raise OSError("the server ignores range requests")
        content_range = first.headers.get("Content-Range", "")
        self.size = int(content_range.rsplit("/", 1)[1])
        self.requests = 0
        # every request goes to the OSF link again (its redirect to storage
        # is signed and may expire)

    def _request(self, start, end):
        request = urllib.request.Request(self.url, headers={"Range": f"bytes={start}-{end}",
                                                            "User-Agent": "mica-mics-zip-reader"})
        for attempt in range(5):
            try:
                return urllib.request.urlopen(request, timeout=120)
            except OSError:
                if attempt == 4:
                    raise

    def _block(self, index):
        if index not in self.blocks:
            start = index * BLOCK
            end = min(start + BLOCK, self.size) - 1
            self.blocks[index] = self._request(start, end).read()
            self.requests += 1
            if len(self.blocks) > 64:                       # keep memory small
                self.blocks.pop(next(iter(self.blocks)))
        return self.blocks[index]

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=io.SEEK_SET):
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.position, io.SEEK_END: self.size}[whence]
        self.position = max(0, base + offset)
        return self.position

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.position
        n = max(0, min(n, self.size - self.position))
        chunks = []
        while n > 0:
            index, offset = divmod(self.position, BLOCK)
            data = self._block(index)[offset:offset + n]
            chunks.append(data)
            self.position += len(data)
            n -= len(data)
        return b"".join(chunks)

    def readinto(self, buffer):
        data = self.read(len(buffer))
        buffer[:len(data)] = data
        return len(data)


def open_zip(url, whole_dir=None):
    """A ZipFile over the remote archive (range requests), or over a full
    download into whole_dir when range requests don't work and whole_dir is set."""
    try:
        return zipfile.ZipFile(io.BufferedReader(RangeFile(url), buffer_size=BLOCK))
    except OSError as error:
        if whole_dir is None:
            sys.exit(f"cannot read {url} in parts ({error}); rerun with --whole to download the whole zip")
        os.makedirs(whole_dir, exist_ok=True)
        path = os.path.join(whole_dir, "micapipe.zip")
        print(f"  range requests don't work ({error}): downloading the whole zip to {path}")
        urllib.request.urlretrieve(url, path)
        return zipfile.ZipFile(path)


# ----------------------------------------------------------------- file names

def parcellation_pattern(parcellation):
    """'schaefer100' also matches micapipe 0.2's 'schaefer-100' (and back)."""
    letters_digits = re.match(r"^([A-Za-z.]+?)-?(\d+)$", parcellation)
    if letters_digits:
        return re.escape(letters_digits[1]) + "-?" + letters_digits[2]
    return re.escape(parcellation)


def matrix_kind(name, parcellation):
    """'sc', 'edgeLength', 'fc' or None for one file name in the zip."""
    base = os.path.basename(name)
    atlas = f"_atlas-{parcellation_pattern(parcellation)}_"
    if not re.search(atlas, base):
        return None
    if re.search(r"_desc-sc\.txt$", base) or re.search(r"full-connectome\.shape\.gii$", base):
        return "sc"
    if re.search(r"_desc-edgeLength\.txt$", base) or re.search(r"full-edgeLengths\.shape\.gii$", base):
        return "edgeLength"
    if re.search(r"_desc-fc\.txt$", base, re.IGNORECASE) or re.search(r"_desc-FC\.shape\.gii$", base):
        return "fc"
    return None


def participant(name):
    found = re.search(r"sub-([A-Za-z0-9]+)", name)
    return found[1] if found else None


def matrices_in(archive, parcellation):
    """{participant: {kind: member name}} for one parcellation; text files
    before GIFTI when both exist; first FC acquisition only."""
    table = {}
    for name in sorted(archive.namelist(), key=lambda n: (n.endswith(".gii"), n)):
        kind = matrix_kind(name, parcellation)
        subject = participant(name)
        if kind and subject:
            table.setdefault(subject, {}).setdefault(kind, name)
    return table


def all_atlases(archive):
    """Every parcellation name that has some connectivity matrix in the zip."""
    names = set()
    for name in archive.namelist():
        base = os.path.basename(name)
        if re.search(r"(_desc-(sc|fc|edgeLength)\.txt|connectome\.shape\.gii|edgeLengths\.shape\.gii|FC\.shape\.gii)$",
                     base, re.IGNORECASE):
            found = re.search(r"_atlas-([A-Za-z0-9.\-]+?)_", base)
            if found:
                names.add(found[1])
    return sorted(names)


# ----------------------------------------------------------------- reading

def read_gifti_matrix(data):
    """The first data array of a GIFTI file (micapipe's .shape.gii matrices)."""
    root = ElementTree.fromstring(data)
    array = root.find(".//DataArray")
    dims = [int(array.get(f"Dim{i}")) for i in range(int(array.get("Dimensionality")))]
    dtype = {"NIFTI_TYPE_FLOAT32": np.float32, "NIFTI_TYPE_FLOAT64": np.float64,
             "NIFTI_TYPE_INT32": np.int32, "NIFTI_TYPE_UINT8": np.uint8}[array.get("DataType")]
    encoding = array.get("Encoding")
    text = array.find("Data").text or ""
    if encoding == "ASCII":
        values = np.array(text.split(), dtype=dtype)
    else:
        raw = base64.b64decode(text)
        if encoding == "GZipBase64Binary":
            raw = zlib.decompress(raw)
        byte_order = "<" if array.get("Endian", "LittleEndian") == "LittleEndian" else ">"
        values = np.frombuffer(raw, dtype=np.dtype(dtype).newbyteorder(byte_order))
    order = "F" if array.get("ArrayIndexingOrder") == "ColumnMajorOrder" else "C"
    matrix = values.reshape(dims, order=order).astype(float)
    if matrix.ndim == 1:                    # a flattened square matrix
        n = int(round(np.sqrt(matrix.size)))
        matrix = matrix.reshape(n, n)
    return matrix


def read_member(archive, name):
    data = archive.read(name)
    if name.endswith(".gii"):
        return read_gifti_matrix(data)
    return np.loadtxt(io.StringIO(data.decode().replace(",", " ")), ndmin=2)


# ----------------------------------------------------------------- main

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("urls", nargs="+", help="download links of the micapipe zips (newest last)")
    p.add_argument("--list", action="store_true", help="only print the parcellations in each zip")
    p.add_argument("--parcellation", default="schaefer100")
    p.add_argument("--out", default="data/mica_mics/extracted")
    p.add_argument("--whole", action="store_true", help="download the whole zip if range requests fail")
    args = p.parse_args()

    for url in args.urls:
        archive = open_zip(url, os.path.join(args.out, "_whole") if args.whole else None)
        print(f"  {url}: {len(archive.namelist())} files")
        if args.list:
            print("    parcellations:", ", ".join(all_atlases(archive)) or "none found")
            continue
        table = matrices_in(archive, args.parcellation)
        complete = {s: kinds for s, kinds in table.items() if len(kinds) == 3}
        if not complete:
            print(f"    no participant has SC, edge length and FC for {args.parcellation}; "
                  f"parcellations here: {', '.join(all_atlases(archive)) or 'none'}")
            continue
        example = next(iter(complete.values()))
        print(f"    {len(complete)} participants, e.g. " + ", ".join(os.path.basename(v) for v in example.values()))
        for k, (subject, kinds) in enumerate(sorted(complete.items()), 1):
            folder = os.path.join(args.out, f"sub-{subject}")
            os.makedirs(folder, exist_ok=True)
            for kind, name in kinds.items():
                target = os.path.join(folder, f"sub-{subject}_atlas-{args.parcellation}_desc-{kind}.txt")
                if not os.path.isfile(target):
                    np.savetxt(target, read_member(archive, name))
            print(f"\r    extracted {k} / {len(complete)}", end="", flush=True)
        print(f"\n    saved in {args.out}")
        return
    if not args.list:
        sys.exit(f"no zip had the {args.parcellation} matrices")


if __name__ == "__main__":
    main()
