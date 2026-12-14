#!/usr/bin/env python
"""Fetch the MRI data set of the heart showcase and check it.

    python examples/showcases/heart/fetch_data.py --dest <folder> [--zip <downloaded zip>] [--dry-run]

Data: "Reconstructed surfaces and measured valve velocities", figshare, doi:10.6084/m9.figshare.24615102 (posted 2024,
CC BY 4.0), the data of Obermeier, Korte, Vellguth, Barbieri, Hellmeier, Berg and Goubergrits, GAMM-Mitteilungen (2023)
e202370004, doi:10.1002/gamm.202370004. One file, ``Reconstructions&Velocities.zip`` (28 393 495 bytes): 25 closed
left-ventricle surfaces over one cardiac cycle (``time-resolved/``), the end-diastolic valve, atrium and aorta surfaces
(``end-diastolic/``) and the 4D-flow valve velocities (``valve-velocities/``).

Steps: download the zip from figshare (or take ``--zip``), check its size and MD5 against figshare's record, unpack it
into ``<dest>/figshare-24615102/``, find the MRI folder (the one holding ``time-resolved/timepoints.csv``) and check the
fingerprint that ``fluidcraft.cases.bodies.left_heart_3d`` records for its input (SHA-256 over the frame files listed in
``timepoints.csv``) against the value of the recorded showcase runs. The folder printed at the end is the ``--data``
argument of ``examples/showcases/heart/run.py``.

What the solver does with the data (in ``fluidcraft.cases.bodies.left_heart_3d``, at every run, nothing is written back): it puts the
surfaces in a frame at the mitral annulus with lengths in the annulus diameter, smooths the frames in time (a Fourier
series with a spline filter, then a volume-constrained shift along the normal), adds outlet pipes to the vessels, and
raises the least wall thickness between the left atrium and the aortic root from 1.61 mm in the data to 2.56 mm (each
surface moved by at most 0.48 mm) so that the immersed-boundary wall between the two lumens is closed on the grid.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import os
import sys
import urllib.request
import zipfile

ARTICLE = "https://api.figshare.com/v2/articles/24615102"
URL = "https://ndownloader.figshare.com/files/43995981"
NAME = "Reconstructions&Velocities.zip"
SIZE = 28393495
MD5 = "066bfe83e562b8f257edc0b4b8e183d5"
# fluidcraft.cases.bodies.left_heart_3d records sha256 over the frame files it reads (case["sha"] of lv2_G1.json, lv2_G2.json).
FRAMES_SHA256 = "93f0540265a788e92f5c079e2efdd2bb6834e1998872b441184d14d20ef746d0"
CITATION = ("\"Reconstructed surfaces and measured valve velocities\", figshare, doi:10.6084/m9.figshare.24615102 "
            "(posted 2024), CC BY 4.0; article: Obermeier, Korte, Vellguth, Barbieri, Hellmeier, Berg and Goubergrits, "
            "GAMM-Mitteilungen (2023) e202370004, doi:10.1002/gamm.202370004")


def md5sum(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def download(url: str, path: str) -> None:
    tmp = path + ".part"
    req = urllib.request.Request(url, headers={"User-Agent": "fluidcraft-fetch"})
    with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as fh:
        got = 0
        for block in iter(lambda: r.read(1 << 20), b""):
            fh.write(block)
            got += len(block)
            print(f"\r  {got / 2**20:6.1f} of {SIZE / 2**20:.1f} MiB", end="", flush=True)
    print()
    os.replace(tmp, path)


def check_zip(path: str) -> None:
    size = os.path.getsize(path)
    if size != SIZE:
        raise SystemExit(f"{path}: {size} bytes, figshare lists {SIZE}")
    digest = md5sum(path)
    if digest != MD5:
        raise SystemExit(f"{path}: MD5 {digest}, figshare lists {MD5}")
    print(f"zip checked: {SIZE} bytes, MD5 {MD5}")


def unpack(path: str, dest: str) -> None:
    root = os.path.realpath(dest)
    with zipfile.ZipFile(path) as z:
        for m in z.infolist():
            target = os.path.realpath(os.path.join(root, m.filename))
            if not (target == root or target.startswith(root + os.sep)):
                raise SystemExit(f"{path}: entry {m.filename!r} would be written outside {dest}")
        z.extractall(root)


def find_mri(dest: str) -> str:
    hits = [d for d, _, files in os.walk(dest) if "timepoints.csv" in files and os.path.basename(d) == "time-resolved"]
    if len(hits) != 1:
        raise SystemExit(f"expected one time-resolved/timepoints.csv under {dest}, found {len(hits)}")
    return os.path.dirname(hits[0])


def frame_files(mri: str) -> list:
    """The frame files in the order fluidcraft.cases.bodies.left_heart_3d.load_case reads them (column 1 of timepoints.csv)."""
    with open(os.path.join(mri, "time-resolved", "timepoints.csv"), encoding="utf-8-sig", newline="") as fh:
        rows = [r for r in csv.reader(fh, delimiter=";")][1:]
    idx = [int(round(float(r[0]))) for r in rows if r and r[0].strip()]
    return [os.path.join(mri, "time-resolved", f"t{k}.stl") for k in idx]


def fingerprint(mri: str) -> str:
    h = hashlib.sha256()
    for p in frame_files(mri):
        with open(p, "rb") as fh:
            h.update(fh.read())
    return h.hexdigest()


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="examples/showcases/heart/fetch_data.py", description=__doc__.split("\n\n")[0])
    p.add_argument("--dest", required=True, help="folder for the zip and the unpacked data")
    p.add_argument("--zip", default=None, help="an already downloaded Reconstructions&Velocities.zip")
    p.add_argument("--dry-run", action="store_true", help="print the steps, download and write nothing")
    a = p.parse_args(argv)
    dest = os.path.abspath(a.dest)
    zpath = os.path.abspath(a.zip) if a.zip else os.path.join(dest, NAME)
    unpacked = os.path.join(dest, "figshare-24615102")
    print(f"data: {CITATION}")
    if a.dry_run:
        print(f"would download {URL} (file {NAME!r}, {SIZE} bytes; article record {ARTICLE})" if not a.zip
              else f"would use {zpath}")
        print(f"would check size {SIZE} and MD5 {MD5}")
        print(f"would unpack into {unpacked} and check the frame fingerprint (SHA-256 {FRAMES_SHA256})")
        print(f"then: python examples/showcases/heart/run.py --data {os.path.join(unpacked, '<MRI folder>')} --out <folder>")
        return 0
    os.makedirs(dest, exist_ok=True)
    if not os.path.exists(zpath):
        print(f"downloading {URL}")
        download(URL, zpath)
    check_zip(zpath)
    os.makedirs(unpacked, exist_ok=True)
    unpack(zpath, unpacked)
    mri = find_mri(unpacked)
    got = fingerprint(mri)
    if got != FRAMES_SHA256:
        print(f"frame fingerprint {got} differs from the recorded {FRAMES_SHA256}", file=sys.stderr)
        return 1
    print(f"frame fingerprint matches the recorded runs ({len(frame_files(mri))} frames)")
    print(f"MRI folder (the --data argument): {mri}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
