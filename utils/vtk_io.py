"""
vtk_io.py
----------
Minimal legacy-VTK (.vtk) POLYDATA point reading, in pure NumPy.

WHY THIS FILE EXISTS: the PPCNet dataset (Projection-Conditioned Point
Cloud Reconstruction of Spinal Vertebrae from Biplanar Radiographs, MICCAI
2026 MLMI workshop; 1,037 patients derived from VerSe + CTSpine1K, lumbar
spine L1-L5, 105 held-out test patients) ships its ground-truth lumbar
vertebra point clouds as legacy VTK (.vtk) files. We only need the GROUND
TRUTH 3D point clouds from this dataset for our completion task (we
IGNORE PPCNet's own inputs -- the biplanar DRR images and their projection
matrices -- since our contribution synthesizes its own partial/incomplete
clouds from a complete cloud, the same way prepare_mug500.py does for
MUG500+; see that file's docstring and data/prepare_ppcnet.py).

HONESTY NOTE (same spirit as utils/stl_io.py's own note about MUG500+):
this reader was written against the PUBLISHED, STANDARD legacy-VTK file
format specification (the "# vtk DataFile Version X.Y" header, ASCII or
BINARY, DATASET POLYDATA, POINTS <n> <dtype>), NOT against an actual
downloaded PPCNet .vtk file -- the dataset could not be downloaded/opened
from this sandbox (no verified, reachable file listing). Before trusting
this on real data: download ONE real PPCNet .vtk file, run
`python utils/vtk_io.py --inspect <path>` (see __main__ below) and confirm
it prints a sane point count and coordinate range for a single vertebra
(roughly tens of mm across, per the paper's reported ~2-5mm error scale),
exactly the same "verify before trusting" step this project already took
for MUG500+'s .stl files (section 11 of README.md).

Supports:
  - ASCII legacy VTK POLYDATA with a POINTS section (float or double)
  - BINARY legacy VTK POLYDATA with a POINTS section (float or double,
    big-endian per the VTK spec)
Only the POINTS block is parsed (we need coordinates only, not
POLYGONS/VERTICES/LINES connectivity -- PPCNet's outputs are described as
point clouds, not meshes, so there is likely no connectivity to read
anyway).
"""

from __future__ import annotations
import numpy as np


def read_vtk_points(path: str) -> np.ndarray:
    """
    Reads the POINTS block of a legacy VTK file (ASCII or BINARY).

    Returns:
        (N, 3) float64 array of point coordinates.
    """
    with open(path, "rb") as f:
        raw = f.read()

    # Legacy VTK header is always ASCII text, even in BINARY-mode files
    # (only the POINTS/CELLS data blocks after the header are raw binary),
    # so it is always safe to decode the first few lines as text to find
    # out which mode we are in and where the POINTS block starts.
    header_text = raw[:2000].decode("ascii", errors="ignore")
    lines = header_text.splitlines()
    if not lines or not lines[0].startswith("# vtk DataFile"):
        raise ValueError(f"{path!r} does not look like a legacy VTK file (bad header line)")

    mode = None
    for line in lines[:6]:
        stripped = line.strip().upper()
        if stripped == "ASCII":
            mode = "ascii"
            break
        if stripped == "BINARY":
            mode = "binary"
            break
    if mode is None:
        raise ValueError(f"{path!r}: could not find ASCII/BINARY mode line in header")

    if mode == "ascii":
        return _read_points_ascii(raw.decode("ascii", errors="ignore"))
    return _read_points_binary(raw)


def _find_points_line(text_lines: list[str]) -> tuple[int, int, str]:
    """Returns (line_index, n_points, dtype_str) for the 'POINTS n dtype' line."""
    for i, line in enumerate(text_lines):
        parts = line.split()
        if len(parts) >= 3 and parts[0].upper() == "POINTS":
            n_points = int(parts[1])
            dtype_str = parts[2].lower()
            return i, n_points, dtype_str
    raise ValueError("no 'POINTS <n> <dtype>' line found in VTK file")


def _read_points_ascii(text: str) -> np.ndarray:
    lines = text.splitlines()
    idx, n_points, _dtype_str = _find_points_line(lines)

    # Coordinates follow the POINTS line, whitespace/newline-separated,
    # possibly wrapped across multiple lines (standard for VTK ASCII).
    values: list[float] = []
    needed = n_points * 3
    for line in lines[idx + 1:]:
        if len(values) >= needed:
            break
        stripped = line.strip()
        if not stripped:
            continue
        # Stop if we hit the next section keyword instead of numbers.
        first_tok = stripped.split()[0]
        if first_tok.isalpha() and first_tok.isupper():
            break
        values.extend(float(v) for v in stripped.split())

    if len(values) < needed:
        raise ValueError(
            f"VTK ASCII POINTS block: expected {needed} floats ({n_points} points x 3), "
            f"found only {len(values)} -- file may be truncated or malformed"
        )
    arr = np.array(values[:needed], dtype=np.float64).reshape(n_points, 3)
    return arr


def _read_points_binary(raw: bytes) -> np.ndarray:
    # Find the POINTS header line within the leading ASCII portion, then
    # compute the exact byte offset where binary data starts (immediately
    # after the newline following "POINTS n dtype").
    header_region = raw[:4000]
    text = header_region.decode("ascii", errors="ignore")
    lines = text.splitlines()
    idx, n_points, dtype_str = _find_points_line(lines)

    # Re-locate the exact byte offset of the end of the POINTS line in the
    # ORIGINAL byte stream (can't just use the decoded-text line lengths,
    # since those may not round-trip byte-for-byte in edge cases).
    marker = f"POINTS {n_points} ".encode("ascii")
    pos = raw.find(marker)
    if pos == -1:
        raise ValueError("could not locate POINTS marker in binary VTK file")
    newline_pos = raw.find(b"\n", pos)
    if newline_pos == -1:
        raise ValueError("malformed VTK file: no newline after POINTS header line")
    data_start = newline_pos + 1

    if dtype_str in ("float", "float32"):
        dtype = np.dtype(">f4")  # VTK legacy binary is big-endian
    elif dtype_str in ("double", "float64"):
        dtype = np.dtype(">f8")
    else:
        raise ValueError(f"unsupported VTK POINTS dtype: {dtype_str!r}")

    n_values = n_points * 3
    n_bytes = n_values * dtype.itemsize
    chunk = raw[data_start:data_start + n_bytes]
    if len(chunk) < n_bytes:
        raise ValueError(
            f"VTK BINARY POINTS block: expected {n_bytes} bytes, found {len(chunk)} -- "
            f"file may be truncated"
        )
    arr = np.frombuffer(chunk, dtype=dtype, count=n_values).astype(np.float64).reshape(n_points, 3)
    return arr


# ---------------------------------------------------------------------
# Tiny ASCII VTK writer, used only by the self-test below (and usable as
# a quick way to hand-build a fixture file while debugging a real one).
# ---------------------------------------------------------------------
def _write_ascii_vtk_points(path: str, points: np.ndarray) -> None:
    n = points.shape[0]
    with open(path, "w") as f:
        f.write("# vtk DataFile Version 3.0\n")
        f.write("synthetic test point cloud\n")
        f.write("ASCII\n")
        f.write("DATASET POLYDATA\n")
        f.write(f"POINTS {n} float\n")
        for p in points:
            f.write(f"{p[0]} {p[1]} {p[2]}\n")


def _write_binary_vtk_points(path: str, points: np.ndarray) -> None:
    n = points.shape[0]
    with open(path, "wb") as f:
        f.write(b"# vtk DataFile Version 3.0\n")
        f.write(b"synthetic test point cloud\n")
        f.write(b"BINARY\n")
        f.write(b"DATASET POLYDATA\n")
        f.write(f"POINTS {n} float\n".encode("ascii"))
        f.write(points.astype(">f4").tobytes())
        f.write(b"\n")


if __name__ == "__main__":
    import sys
    import tempfile
    import os

    if len(sys.argv) >= 3 and sys.argv[1] == "--inspect":
        pts = read_vtk_points(sys.argv[2])
        print(f"{sys.argv[2]}: {pts.shape[0]} points")
        print(f"  bounding box min={pts.min(axis=0)}  max={pts.max(axis=0)}")
        print(f"  centroid={pts.mean(axis=0)}")
        raise SystemExit(0)

    rng = np.random.default_rng(0)
    pts = rng.uniform(-30, 30, size=(2048, 3)).astype(np.float64)

    with tempfile.TemporaryDirectory() as tmp:
        ascii_path = os.path.join(tmp, "test_ascii.vtk")
        _write_ascii_vtk_points(ascii_path, pts)
        read_ascii = read_vtk_points(ascii_path)
        assert read_ascii.shape == pts.shape
        max_err = np.max(np.abs(read_ascii - pts))
        print(f"[ascii]  round-trip max abs error = {max_err:.2e} (expected small, ASCII text precision)")
        assert max_err < 1e-3

        binary_path = os.path.join(tmp, "test_binary.vtk")
        _write_binary_vtk_points(binary_path, pts)
        read_binary = read_vtk_points(binary_path)
        assert read_binary.shape == pts.shape
        max_err_bin = np.max(np.abs(read_binary.astype(np.float32) - pts.astype(np.float32)))
        print(f"[binary] round-trip max abs error = {max_err_bin:.2e} (expected ~0, float32 binary)")
        assert max_err_bin < 1e-3

    print("\nvtk_io.py self-test PASSED (ASCII + BINARY legacy VTK POINTS round-trip verified).")
