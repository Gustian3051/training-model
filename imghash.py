"""Deteksi near-duplicate (dHash) tanpa dependensi tambahan selain Pillow/numpy.

Hash dihitung untuk gambar asli dan versi cermin horizontalnya, sehingga foto yang
sama yang di-flip tetap terdeteksi. Jarak pasangan = min(jarak ke asli, jarak ke cermin).
"""
from __future__ import annotations
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

_POPCOUNT = np.array([bin(i).count('1') for i in range(256)], dtype=np.uint8)


def dhash_pair(path: Path, size: int) -> np.ndarray:
    """Return array (2, bytes): hash asli dan hash cermin."""
    with Image.open(path) as im:
        if getattr(im, 'is_animated', False):
            im.seek(0)
        gray = ImageOps.exif_transpose(im).convert('L')
    out = []
    for img in (gray, ImageOps.mirror(gray)):
        small = img.resize((size + 1, size), Image.Resampling.LANCZOS)
        a = np.asarray(small, dtype=np.int16)
        out.append(np.packbits((a[:, 1:] > a[:, :-1]).ravel()))
    return np.stack(out)


def hash_images(paths: list[Path], size: int, progress_every: int = 250) -> np.ndarray:
    hashes = []
    for i, path in enumerate(paths, 1):
        try:
            hashes.append(dhash_pair(path, size))
        except Exception as exc:  # gambar rusak harus terlihat, bukan dilewati diam-diam
            raise RuntimeError(f'Gagal menghitung hash: {path} | {exc}') from exc
        if progress_every and (i % progress_every == 0 or i == len(paths)):
            print(f'  hash {i}/{len(paths)}', flush=True)
    return np.stack(hashes) if hashes else np.zeros((0, 2, 1), dtype=np.uint8)


def near_duplicate_pairs(hashes: np.ndarray, max_distance: int) -> list[tuple[int, int, int]]:
    """Semua pasangan (i, j, jarak) dengan i<j dan jarak <= max_distance."""
    pairs = []
    n = len(hashes)
    for i in range(n - 1):
        rest = hashes[i + 1:]
        d_plain = _POPCOUNT[np.bitwise_xor(rest[:, 0], hashes[i, 0])].sum(axis=1, dtype=np.int32)
        d_mirror = _POPCOUNT[np.bitwise_xor(rest[:, 0], hashes[i, 1])].sum(axis=1, dtype=np.int32)
        dist = np.minimum(d_plain, d_mirror)
        for k in np.flatnonzero(dist <= max_distance):
            pairs.append((i, i + 1 + int(k), int(dist[k])))
    return pairs


def group_labels(n: int, pairs) -> list[int]:
    """Union-find: label grup (indeks akar) untuk tiap elemen 0..n-1."""
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, j, *_ in pairs:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[max(ri, rj)] = min(ri, rj)
    return [find(i) for i in range(n)]
