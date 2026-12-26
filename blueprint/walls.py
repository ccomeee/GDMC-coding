"""City wall: a ring that follows the outline of the town and the lie of the land.

The wall is not a rectangle around the build area. It runs at a fixed distance
(``distance``) outside everything it is asked to enclose (the houses, streets and lanterns;
the fields lie outside it), so it bends with the town's real shape, and its top follows the
ground column by column, so it climbs and drops with the hills instead of flattening them.

It stays closed: a narrow stretch of water (a stream, at most ``maxCrossing`` wall columns)
is crossed on a foundation down to the bed, and so is a thin crust over a cave. A river (at
most ``maxBridge`` cells across) is crossed on an arched bridge, so the town's two banks share
one wall. Only a wide lake or the sea is left open, as a moat, rather than walling it in.

* Gates: where the line from the plaza through each main direction meets the wall, or
  shifted along the wall (``_GATE_SHIFTS``) when that spot has water right outside or no
  street reaches it; a road runs from the nearest street, through the gate, a few cells out
  into the country.
* Walkway: the inner half of the wall is one block lower than the outer half, which carries
  crenellations, so guards can walk on top. Ladders beside every gate lead up.
* Towers: every ``towerSpacing`` cells along the wall, taller, crenellated and lit.

``planWall`` is pure data; ``buildWall`` places the blocks.
"""

from __future__ import annotations

import math
import random
from collections import deque
from dataclasses import dataclass, field

import numpy as np
from gdpc import Block, Editor
from gdpc.vector_tools import ivec2, ivec3

from nbt_builder import placementSettings

from .blueprint import _STEPS, Blueprint, Road, _dilate, _roadCostField, _toCorners, _tracePath, _validCenters

# Sideways shifts tried for a gate, from the plaza's axis outwards.
_WALL_HEIGHT = 5  # wall top above its own ground (see Wall.height)
_GATE_SHIFTS = (0, 8, -8, 16, -16, 24, -24, 32, -32, 40, -40, 48, -48)
_SHORE = 2  # water this close to the wall's land is walled over along a bank
_PIER_EVERY = 9  # bridge piers this far apart: arches of 1, 2, 3, 3, 2, 1 blocks of headroom
_ARCH_RISE = 3  # air above the water under the middle of an arch
_MIN_ARCH_WATER = 5  # a row with less water than this is walled solid

__all__ = ["Wall", "buildWall", "planWall"]

_DIRS = ("south", "west", "north", "east")  # same order as nbt_builder.DIRECTIONS / _STEPS


@dataclass
class Wall:
    cells: set[tuple[int, int]]                 # world XZ of every wall column
    outer: set[tuple[int, int]]                 # the outer half (crenellated)
    gates: list[tuple[int, int]]                # centre of each gate (world XZ, on the wall)
    openings: set[tuple[int, int]]              # wall columns left open (arched) for the gates
    towers: list[tuple[int, int]]               # tower centres (world XZ)
    ladders: list[tuple[ivec3, str, int]]       # (bottom, facing away from the wall, height)
    inside: np.ndarray | None = None            # local grid: the wall and everything it encloses
    tops: dict[tuple[int, int], int] = field(default_factory=dict)    # wall column: y of its top (outer half)
    arches: dict[tuple[int, int], int] = field(default_factory=dict)  # bridge column: air above the water under it (0 = pier, solid)
    material: dict[str, str] = field(default_factory=dict)
    height: int = 5  # _WALL_HEIGHT


def _materials(biome: str | None) -> dict[str, str]:
    name = (biome or "").lower()
    if "desert" in name or "badlands" in name or "beach" in name:
        return {"body": "sandstone", "top": "sandstone_wall", "accent": "cut_sandstone"}
    if "snow" in name or "frozen" in name or "ice" in name:
        return {"body": "stone_bricks", "top": "stone_brick_wall", "accent": "polished_andesite"}
    return {"body": "stone_bricks", "top": "stone_brick_wall", "accent": "cobblestone"}


def planWall(
    blueprint: Blueprint,
    used: np.ndarray,
    water: np.ndarray | None,
    seed: int | None = None,
    distance: int = 4,
    thickness: int = 2,
    towerSpacing: int = 36,
    gateRoadOut: int = 6,
    maxCrossing: int = 12,
    maxBridge: int = 32,
) -> Wall | None:
    """Plan the wall around everything in ``used`` (local grid of ``blueprint.heightmap``).

    water: True where the surface is water (not the thin crusts of ``blueprint.hollow``, which
    the wall crosses on a foundation). A patch of water on the wall's line of at most
    ``maxCrossing`` columns is walled over; a river at most ``maxBridge`` cells across is
    crossed on an arched bridge (``Wall.arches``); a larger water (a lake, the sea) is left open.

    New gate roads are appended to ``blueprint.roads``. Returns None when the town leaves no
    room for a wall inside the area.
    """
    rng = random.Random(seed)
    area = blueprint.area
    ox, oz = area.offset.x, area.offset.y
    heights = np.asarray(blueprint.heightmap)
    sizeX, sizeZ = heights.shape
    wet = np.zeros(heights.shape, dtype=bool) if water is None else np.asarray(water, dtype=bool)

    # The wall occupies distances distance+1 .. distance+thickness from the town.
    grown = _dilate(used, 2 * (distance + thickness) + 1)
    # Outside = reachable from the area border without crossing the grown town (no holes).
    outside = np.zeros(heights.shape, dtype=bool)
    queue = deque()
    for x in range(sizeX):
        for z in (0, sizeZ - 1):
            if not grown[x, z] and not outside[x, z]:
                outside[x, z] = True
                queue.append((x, z))
    for z in range(sizeZ):
        for x in (0, sizeX - 1):
            if not grown[x, z] and not outside[x, z]:
                outside[x, z] = True
                queue.append((x, z))
    while queue:
        x, z = queue.popleft()
        for dx, dz in _STEPS:
            nx, nz = x + dx, z + dz
            if 0 <= nx < sizeX and 0 <= nz < sizeZ and not outside[nx, nz] and not grown[nx, nz]:
                outside[nx, nz] = True
                queue.append((nx, nz))
    if not outside.any():
        return None
    interior = ~outside
    ring = interior & _dilate(outside, 2 * thickness + 1)
    outerRing = ring & _dilate(outside, 3)
    ring[0, :], ring[-1, :], ring[:, 0], ring[:, -1] = False, False, False, False
    # Water on the wall's line: a stream is walled over, a wide river or lake is left open.
    pending = ring & wet
    arches: dict[tuple[int, int], int] = {}
    # Along a bank the line weaves in and out of the water; cutting all of it would leave the
    # land bits standing as loose pillars. Water within _SHORE of the wall's land stays walled,
    # so the wall runs on along the shore, footed on the bottom.
    shore = _dilate(ring & ~wet, 2 * _SHORE + 1)
    seen = np.zeros(heights.shape, dtype=bool)
    for sx, sz in zip(*np.nonzero(pending)):
        if seen[sx, sz]:
            continue
        patch = [(int(sx), int(sz))]
        seen[sx, sz] = True
        queue = deque(patch)
        while queue:
            x, z = queue.popleft()
            for dx, dz in _STEPS:
                nx, nz = x + dx, z + dz
                if 0 <= nx < sizeX and 0 <= nz < sizeZ and pending[nx, nz] and not seen[nx, nz]:
                    seen[nx, nz] = True
                    patch.append((nx, nz))
                    queue.append((nx, nz))
        if len(patch) <= maxCrossing:
            continue
        xs = [x for x, _ in patch]
        zs = [z for _, z in patch]
        spanX, spanZ = max(xs) - min(xs) + 1, max(zs) - min(zs) + 1
        if max(spanX, spanZ) <= maxBridge:
            # A river: the wall goes across it on an arched bridge, piers down to the bed.
            alongX = spanX >= spanZ
            start = min(xs) if alongX else min(zs)
            inPatch = set(patch)
            for x, z in patch:
                c, row = (x, z) if alongX else (z, x)
                cell = (lambda k: (k, row)) if alongX else (lambda k: (row, k))
                # This row's own stretch of water: near its banks the wall stands solid, so a
                # shallow edge does not show as a hole at the foot of the wall.
                lo, hi = c, c
                while cell(lo - 1) in inPatch:
                    lo -= 1
                while cell(hi + 1) in inPatch:
                    hi += 1
                offset = (c - start) % _PIER_EVERY  # piers line up across the rows
                d = min(offset, _PIER_EVERY - offset, c - lo, hi - c)
                if hi - lo + 1 < _MIN_ARCH_WATER:
                    d = 0
                arches[(ox + x, oz + z)] = max(0, min(d - 1, _ARCH_RISE))
            continue
        for x, z in patch:  # a lake or the sea: left open, as a moat
            if not shore[x, z]:
                ring[x, z] = False
    hollow = np.zeros(heights.shape, dtype=bool) if blueprint.hollow is None else np.asarray(blueprint.hollow, dtype=bool)
    unsteady = wet | hollow  # no towers or ladders here

    # ---- Gates on the four main directions from the plaza ------------------------------------
    plaza = blueprint.squares[0]
    pcx = plaza.offset.x + plaza.size.x // 2 - ox
    pcz = plaza.offset.y + plaza.size.y // 2 - oz
    width = blueprint.roadWidth
    roadMask = np.zeros(heights.shape, dtype=bool)
    centres = np.zeros(heights.shape, dtype=bool)
    for road in blueprint.roads:
        for c in road.cells():
            centres[c.x - ox, c.y - oz] = True
    roadMask = _dilate(centres, width)
    for x, z in blueprint.roadCells():
        roadMask[x - ox, z - oz] = True
    centres[plaza.offset.x - ox:plaza.offset.x - ox + plaza.size.x, plaza.offset.y - oz:plaza.offset.y - oz + plaza.size.y] = True

    obstacles = (used & ~roadMask) | ring | unsteady
    # Candidate gate lines for each main direction: straight out through the wall, from the
    # plaza's axis or shifted sideways along the wall, so a gate facing a lake moves along to
    # where there is land outside it.
    candidates: list[list[list[tuple[int, int]]]] = []
    for dx, dz in _STEPS:
        sideX, sideZ = -dz, dx
        options: list[list[tuple[int, int]]] = []
        for shift in _GATE_SHIFTS:
            x, z = pcx + sideX * shift, pcz + sideZ * shift
            if not (0 <= x < sizeX and 0 <= z < sizeZ) or outside[x, z]:
                continue
            line: list[tuple[int, int]] = []
            # Walk out to the wall, then through it.
            while 0 <= x < sizeX and 0 <= z < sizeZ and not ring[x, z] and not outside[x, z]:
                x, z = x + dx, z + dz
            while 0 <= x < sizeX and 0 <= z < sizeZ and ring[x, z]:
                line.append((x, z))
                x, z = x + dx, z + dz
            if not line or not (0 <= x < sizeX and 0 <= z < sizeZ):
                continue
            stretch = 0
            for _ in range(gateRoadOut):  # a stretch of road out into the country
                if not (0 <= x < sizeX and 0 <= z < sizeZ) or unsteady[x, z]:
                    break
                line.append((x, z))
                stretch += 1
                x, z = x + dx, z + dz
            if stretch < gateRoadOut:
                continue  # water (or the area's edge) right outside: no use for a gate here
            inner = (line[0][0] - dx, line[0][1] - dz)
            if not (0 <= inner[0] < sizeX and 0 <= inner[1] < sizeZ):
                continue
            # The road's full width, wall cells included, must stand on solid ground: no gate
            # road over a stream or along a crust above water.
            lineMask = np.zeros(heights.shape, dtype=bool)
            for c in (inner, *line):
                lineMask[c] = True
            if (_dilate(lineMask, width) & unsteady).any():
                continue
            options.append([inner, *line])
        candidates.append(options)

    openings: set[tuple[int, int]] = set()
    gates: list[tuple[int, int]] = []
    if any(candidates):
        # One search from every street and the plaza; each gate road follows it inwards.
        # Only inside the wall: the search must not wander over the whole countryside.
        blocked = ~_validCenters(obstacles, width) | outside
        for options in candidates:
            for line in options:
                for x, z in line:
                    blocked[x, z] = False
        cost, pred = _roadCostField(blocked, centres, heights, 4.0, 2.0)
        for options in candidates:
            for line in options:  # the first one (nearest the plaza's axis) the streets reach
                sx, sz = line[0]
                d = int(cost[sx, sz].argmin())
                if not np.isfinite(cost[sx, sz, d]):
                    continue
                path = list(reversed(_tracePath(pred, sx, sz, d)))  # street ... inner cell
                full = path + line[1:]
                blueprint.roads.append(Road(tuple(ivec2(ox + x, oz + z) for x, z in _toCorners(full))))
                wallCells = [c for c in line if ring[c]]
                gates.append((ox + wallCells[len(wallCells) // 2][0], oz + wallCells[len(wallCells) // 2][1]))
                # Every wall column the road's full width passes is opened (also where the
                # wall runs slanted or bends back across the road).
                gateRoad = np.zeros(heights.shape, dtype=bool)
                for x, z in full:
                    gateRoad[x, z] = True
                for ax, az in zip(*np.nonzero(_dilate(gateRoad, width) & ring)):
                    openings.add((ox + int(ax), oz + int(az)))
                break

    # The gate roads are roads too, for the towers and ladders below.
    for road in blueprint.roads:
        for c in road.cells():
            centres[c.x - ox, c.y - oz] = True
    roadMask |= _dilate(centres, width)

    # ---- Towers, spread along the wall ------------------------------------------------------
    outerCells = [(int(x), int(z)) for x, z in zip(*np.nonzero(outerRing & ring))]
    outerCells.sort(key=lambda c: math.atan2(c[1] - pcz, c[0] - pcx))
    towers: list[tuple[int, int]] = []
    gateLocal = [(gx - ox, gz - oz) for gx, gz in gates]
    for x, z in outerCells:
        if any(max(abs(x - tx), abs(z - tz)) < towerSpacing for tx, tz in towers):
            continue
        if any(max(abs(x - gx), abs(z - gz)) < 6 for gx, gz in gateLocal):
            continue
        patch = (slice(max(0, x - 2), x + 3), slice(max(0, z - 2), z + 3))
        if unsteady[patch].any() or roadMask[patch].any() or (used[patch]).any():
            continue
        towers.append((x, z))

    # ---- Height of the top ---------------------------------------------------------------------
    # The top never dips far below the land around it: across a ravine or a stream it stays
    # _CLEARANCE above the highest dry ground within _TOP_REACH, so nobody steps over it.
    land = np.where(wet, -(1 << 20), heights)
    tops: dict[tuple[int, int], int] = {}
    for x, z in zip(*np.nonzero(ring)):
        window = land[max(0, x - _TOP_REACH):x + _TOP_REACH + 1, max(0, z - _TOP_REACH):z + _TOP_REACH + 1]
        tops[(ox + int(x), oz + int(z))] = max(int(heights[x, z]) + _WALL_HEIGHT, int(window.max()) + _CLEARANCE)

    # ---- Ladders up to the walkway beside each gate ------------------------------------------
    ladders: list[tuple[ivec3, str, int]] = []
    inner = ring & ~outerRing
    free = ~(used | roadMask | ring | unsteady)
    for gx, gz in gateLocal:
        done = False
        for r in range(width, width + 6):
            for x in range(gx - r, gx + r + 1):
                for z in range(gz - r, gz + r + 1):
                    if done or not (0 <= x < sizeX and 0 <= z < sizeZ) or not inner[x, z]:
                        continue
                    if (ox + x, oz + z) in openings:
                        continue
                    for side, (dx, dz) in zip(_DIRS, _STEPS):
                        lx, lz = x + dx, z + dz  # the ladder stands here, on the town side
                        if 0 <= lx < sizeX and 0 <= lz < sizeZ and free[lx, lz] and interior[lx, lz]:
                            top = tops[(ox + x, oz + z)] - 1  # the walkway
                            bottom = int(heights[lx, lz])
                            if top - bottom + 1 < 2:
                                continue
                            ladders.append((ivec3(ox + lx, bottom, oz + lz), side, top - bottom + 1))
                            free[lx, lz] = False
                            done = True
                            break
            if done:
                break

    biomes = [p.biome for p in blueprint.placements if p.biome]
    biome = max(set(biomes), key=biomes.count) if biomes else None
    _ = rng  # reserved for future variation
    return Wall(
        cells={(ox + int(x), oz + int(z)) for x, z in zip(*np.nonzero(ring))},
        outer={(ox + int(x), oz + int(z)) for x, z in zip(*np.nonzero(ring & outerRing))},
        gates=gates, openings=openings,
        towers=[(ox + x, oz + z) for x, z in towers], ladders=ladders,
        material=_materials(biome), inside=interior,
        arches={c: d for c, d in arches.items() if ring[c[0] - ox, c[1] - oz]}, tops=tops,
    )


_SINKS = frozenset({
    "minecraft:air", "minecraft:cave_air", "minecraft:water", "minecraft:lava", "minecraft:seagrass",
    "minecraft:tall_seagrass", "minecraft:kelp", "minecraft:kelp_plant", "minecraft:bubble_column",
    "minecraft:short_grass", "minecraft:tall_grass", "minecraft:fern",
})
_MAX_FOOTING = 40  # deepest foundation under one wall column
_TOP_REACH = 2     # the wall top is measured against dry ground this close ...
_CLEARANCE = 3     # ... and stays at least this far above it


def buildWall(
    editor: Editor, blueprint: Blueprint, wall: Wall, seed: int | None = None, worldSlice=None,
) -> None:
    """Place the wall, its gates (open arches), walkway, towers and ladders.

    worldSlice (read before building): where a wall column stands over water or a hollow, its
    foundation is carried down to solid ground; without it the wall starts one block down.
    """
    rng = random.Random(seed)
    ox, oz = blueprint.area.offset.x, blueprint.area.offset.y
    heights = np.asarray(blueprint.heightmap)
    body = wall.material["body"]
    mossy = {"stone_bricks": ["mossy_stone_bricks", "cracked_stone_bricks"], "sandstone": ["smooth_sandstone"]}
    H = wall.height

    def g(x: int, z: int) -> int:
        return int(heights[x - ox, z - oz])

    def bodyBlock() -> Block:
        if rng.random() < 0.18 and body in mossy:
            return Block(f"minecraft:{rng.choice(mossy[body])}")
        return Block(f"minecraft:{body}")

    def footing(x: int, z: int, top: int) -> None:
        """Carry a column down from ``top`` through water, air and plants to solid ground."""
        if worldSlice is None:
            return
        y = top
        for _ in range(_MAX_FOOTING):
            if worldSlice.getBlockGlobal(ivec3(x, y, z)).id not in _SINKS:
                return
            editor.placeBlockGlobal(ivec3(x, y, z), bodyBlock())
            y -= 1
        msg = f"no ground within {_MAX_FOOTING} blocks under the wall at {(x, top, z)}"
        raise RuntimeError(msg)

    with placementSettings(editor):
        for x, z in wall.cells:
            y0 = g(x, z)
            arch = wall.arches.get((x, z))
            if (x, z) not in wall.openings and not arch:
                footing(x, z, y0 - 2)  # also a bridge pier (arch == 0), down to the river bed
            outer = (x, z) in wall.outer
            top = wall.tops.get((x, z), y0 + H)
            topY = top if outer else top - 1  # inner half: one lower, the walkway
            start = y0 + 4 if (x, z) in wall.openings else y0 - 1  # gates: an arch over the road
            if arch:
                # Between two piers the underside steps up to the middle: the water runs on
                # under the wall (``arch`` blocks of air above it, up to _ARCH_RISE).
                start = y0 + arch
            for y in range(start, topY + 1):
                editor.placeBlockGlobal(ivec3(x, y, z), bodyBlock())
            if (x, z) in wall.openings:
                for y in range(y0, y0 + 4):
                    editor.placeBlockGlobal(ivec3(x, y, z), Block("minecraft:air"))
            elif outer and (x + z) % 2 == 0:
                editor.placeBlockGlobal(ivec3(x, topY + 1, z), Block(f"minecraft:{wall.material['top']}"))
            elif not outer:
                for y in range(topY + 1, topY + 3):
                    editor.placeBlockGlobal(ivec3(x, y, z), Block("minecraft:air"))
        for tx, tz in wall.towers:
            base = min(g(x, z) for x in range(tx - 2, tx + 3) for z in range(tz - 2, tz + 3))
            top = max(g(x, z) for x in range(tx - 2, tx + 3) for z in range(tz - 2, tz + 3)) + H + 3
            for x in range(tx - 2, tx + 3):
                for z in range(tz - 2, tz + 3):
                    footing(x, z, base - 2)
                    for y in range(base - 1, top + 1):
                        editor.placeBlockGlobal(ivec3(x, y, z), bodyBlock())
                    edge = abs(x - tx) == 2 or abs(z - tz) == 2
                    if edge and (x + z) % 2 == 0:
                        editor.placeBlockGlobal(ivec3(x, top + 1, z), Block(f"minecraft:{wall.material['top']}"))
            editor.placeBlockGlobal(ivec3(tx, top + 1, tz), Block(f"minecraft:{wall.material['accent']}"))
            editor.placeBlockGlobal(ivec3(tx, top + 2, tz), Block("minecraft:lantern"))
        for bottom, facing, height in wall.ladders:
            for i in range(height):
                editor.placeBlockGlobal(bottom + ivec3(0, i, 0), Block("minecraft:ladder", {"facing": facing}))
