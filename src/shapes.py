"""Draw Brazil from the postcode points in the data: an outline, state lines and one cell per postcode area.

The outline is approximate. It is accurate where people live and smoothed over the empty Amazon.
"""
import json

import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.spatial import Voronoi, cKDTree

from network import ROOT

STEP = 0.1  # grid size in degrees
WEST, SOUTH, EAST, NORTH = -76.0, -36.0, -32.0, 8.0


def disc(km):
    n = int(round(km / 111 / STEP))
    y, x = np.ogrid[-n:n + 1, -n:n + 1]
    return x * x + y * y <= n * n


def land(lat, lng):
    """Grid squares that belong to the country: near a postcode, with the gaps between them filled in."""
    shape = int((NORTH - SOUTH) / STEP), int((EAST - WEST) / STEP)
    grid = np.zeros(shape, bool)
    grid[((lat - SOUTH) / STEP).astype(int), ((lng - WEST) / STEP).astype(int)] = True
    grid = ndimage.binary_opening(ndimage.binary_dilation(grid, disc(15)), disc(12))
    close = lambda km: ndimage.binary_erosion(ndimage.binary_dilation(grid, disc(km)), disc(km), border_value=1)
    coast, inner = close(70), close(420)
    rows, cols = np.indices(shape)
    y, x = SOUTH + rows * STEP, WEST + cols * STEP
    amazon = ((x < -47) & (y > -19)) | ((x < -54) & (y > -21.7))  # few people, so the points alone leave large holes
    mask = ndimage.binary_fill_holes(coast | (inner & amazon))
    label, n = ndimage.label(mask)
    return label == 1 + np.argmax(ndimage.sum(mask, label, range(1, n + 1)))


def trace(mask, blur=0.9):
    """Follow the edge of the mask as one smooth line (marching squares)."""
    f = ndimage.gaussian_filter(mask.astype(float), blur) - 0.5
    links = {}
    cut = lambda a, b: a / (a - b)
    for r, c in zip(*np.nonzero((ndimage.maximum_filter(f, 2, origin=-1) > 0) & (ndimage.minimum_filter(f, 2, origin=-1) <= 0))):
        if r + 1 >= f.shape[0] or c + 1 >= f.shape[1]:
            continue
        a, b, d, e = f[r, c], f[r, c + 1], f[r + 1, c + 1], f[r + 1, c]
        side = []
        if (a > 0) != (b > 0): side.append((("h", r, c), (c + cut(a, b), r)))
        if (b > 0) != (d > 0): side.append((("v", r, c + 1), (c + 1, r + cut(b, d))))
        if (d > 0) != (e > 0): side.append((("h", r + 1, c), (c + cut(e, d), r + 1)))
        if (e > 0) != (a > 0): side.append((("v", r, c), (c, r + cut(a, e))))
        for p, q in zip(side[::2], side[1::2]):
            links.setdefault(p[0], []).append(q); links.setdefault(q[0], []).append(p)
    loops, seen = [], set()
    for start in links:
        line, key = [], start
        while key not in seen:
            seen.add(key)
            nxt = [x for x in links[key] if x[0] not in seen]
            if not nxt:
                break
            line.append(nxt[0][1]); key = nxt[0][0]
        if len(line) > 20:
            loops.append(line)
    best = np.array(max(loops, key=len))
    return np.c_[SOUTH + (best[:, 1] + .5) * STEP, WEST + (best[:, 0] + .5) * STEP]


def thin(p, tol=0.03):
    """Drop points that barely change the line (Douglas-Peucker)."""
    keep, todo = np.zeros(len(p), bool), [(0, len(p) - 1)]
    keep[[0, -1]] = True
    while todo:
        i, j = todo.pop()
        if j - i < 2:
            continue
        a, v = p[i], p[j] - p[i]
        d = np.abs(v[0] * (p[i + 1:j, 1] - a[1]) - v[1] * (p[i + 1:j, 0] - a[0])) / max(np.hypot(*v), 1e-9)
        k = int(d.argmax())
        if d[k] > tol:
            keep[i + 1 + k] = True
            todo += [(i, i + 1 + k), (i + 1 + k, j)]
    return p[keep]


def cells(zone):
    """One cell per postcode area, and the edges where two states meet."""
    k = np.cos(np.radians(15))  # so that cells are nearest by distance, not by degrees
    pts = zone[["lat", "lng"]].to_numpy() * [1, k]
    pts = pts + np.random.default_rng(1).normal(0, 1e-5, pts.shape)
    far = np.array([[-150, -200], [-150, 100], [120, -200], [120, 100]])
    v = Voronoi(np.vstack([pts, far]))
    box = lambda p: np.c_[np.clip(p[:, 0], -40, 12), np.clip(p[:, 1] / k, -82, -28)]
    corner = box(v.vertices)
    out = [np.round(corner[v.regions[v.point_region[i]]], 3).tolist() for i in range(len(pts))]
    state = zone.state.to_numpy()
    lines = [np.round(corner[e], 3).tolist() for (a, b), e in zip(v.ridge_points, v.ridge_vertices) if max(a, b) < len(pts) and -1 not in e and state[a] != state[b]]
    return out, lines


def names(mask, zone):
    """Where to write each state's initials, and how much room there is (in grid squares)."""
    r, c = np.nonzero(mask)
    lat, lng = SOUTH + (r + .5) * STEP, WEST + (c + .5) * STEP
    k = np.cos(np.radians(15))
    state = zone.state.to_numpy()[cKDTree(np.c_[zone.lat, zone.lng * k]).query(np.c_[lat, lng * k])[1]]
    return [[s, round(lat[state == s].mean(), 2), round(lng[state == s].mean(), 2), int((state == s).sum())] for s in sorted(set(state))]


def main():
    geo = pd.read_csv(ROOT / "raw/olist_geolocation_dataset.csv", usecols=[1, 2]).set_axis(["lat", "lng"], axis=1)
    geo = geo[geo.lat.between(-34, 5.5) & geo.lng.between(-74, -34)]
    zone = pd.read_csv(ROOT / "data/zones.csv", dtype={"zone": str})
    mask = land(geo.lat.to_numpy(), geo.lng.to_numpy())
    outline = thin(trace(mask))
    shape, lines = cells(zone)
    json.dump({"outline": np.round(outline, 2).tolist(), "cells": shape, "states": lines, "names": names(mask, zone)}, open(ROOT / "data/shapes.json", "w"), separators=(",", ":"))
    print(len(outline), "outline points,", len(shape), "cells,", len(lines), "state edges")


if __name__ == "__main__":
    main()
