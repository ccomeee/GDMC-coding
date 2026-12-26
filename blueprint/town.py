"""Town blueprint: streets first, then buildings along them.

Unlike ``planVillage`` (one building at a time, each with its own road searched over the
whole map), the town is laid out the way a real village grows:

1. Plaza: a square near the centre of the area, on the flattest ground there. Judges start
   at the centre of the map, so that is where the village begins.
2. Main streets: up to four, out from the middle of each side of the plaza. A street runs
   straight; at a step of more than one block, water or a building it makes a right-angle
   detour of a few cells and carries on (at most twice). It stops at the area border, at
   another street (joining it), or when it would run alongside another street.
3. Functional buildings (``required``): the first one (the church) as close to the plaza as
   possible, the others spread around it, all facing the plaza or a main street.
4. Side streets: branch off the main streets (and off each other, three levels deep) at
   uneven intervals of 0.8 .. 1.3 x ``spacing``, each street drawing its own, so they do not
   line up into a grid (judges mark rigid grids down) and most junctions are T-shaped. Two
   parallel streets keep at least ``spacing / 2`` apart. Some branches are skipped
   (``branchChance``). Streets stay straight with right-angle turns only.
5. Houses (``fill``): placed from the plaza outwards, door facing a street (with a short
   drive of up to ``maxSetback`` cells when the house cannot sit right at the street).
   Building stops at ``maxBuildings`` (by default it grows with the area, up to a cap), so a
   big map gets a village with countryside around it instead of being filled.
6. Unused streets are removed: only the streets on the way from the plaza to a door are kept.
7. Room is left around the town: a farm belt and, outside it, a wall belt. The town keeps
   far enough from the area border for both; ``Blueprint.farmZone`` / ``wallZone`` give them.

Roads still only run straight and turn at right angles, and every rule of ``planVillage``
about heights, levels (``upgradeShare``), material variants and stories applies here too.
The result is a ``Blueprint``, built with ``buildBlueprint``.
"""

from __future__ import annotations

import logging
from collections import deque
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from gdpc import Editor
from gdpc.vector_tools import Rect, ivec2, ivec3

import requests

from nbt_builder import DIRECTIONS, woodForBiome
from story import StoryTeller

from .blueprint import (
    _STEPS,
    HEIGHTMAP_TYPE,
    Blueprint,
    doorChestSpot,
    BuildingType,
    Placement,
    Road,
    _bandOffset,
    _dilate,
    _entranceLayout,
    _Option,
    _roadCostField,
    _surfaceBiomes,
    _tracePath,
    _validCenters,
    _windowSums,
    buildBlueprint,
    loadCatalog,
)
from .amenities import Amenities, buildAmenities, planAmenities
from .decor import weatherer
from .terrain import clearTrees, groundHeights, hollowGround

__all__ = ["NoRoomError", "autoBuildingCount", "buildTown", "planTown", "planTownInWorld", "setSafetyRules"]

logger = logging.getLogger(__name__)

_MAX_AUTO_BUILDINGS = 300
_LAND_RADIUS = 40      # plaza choice: how far around it to look for usable land
_EXIT_RING = 8         # plaza choice: the ring around the plaza where steep cells block the way out
_EXIT_WEIGHT = 60.0    # plaza choice: score per share of steep cells in that ring
_RETRY_DISTANCE = 48   # a retried plaza starts at least this far from the failed ones
_PLAZA_TRIES = 4       # planTownInWorld: plazas tried before giving up
_TRADE_MISSES = 3      # a functional type that found no room this often is not tried again
_HOUSES_PER_TRADE = 12  # one more of the same trade per this many houses (beyond two)


class NoRoomError(ValueError):
    """The required buildings ``missing`` found no room around the plaza at ``plaza``
    (world XZ)."""

    def __init__(self, msg: str, plaza: tuple[int, int], missing: Sequence[str] = ()) -> None:
        super().__init__(msg)
        self.plaza = plaza
        self.missing = list(missing)
_MAX_STREET_STEP = 1   # largest height change between two neighbouring street cells
_MAX_DOOR_STEP = 3.0   # largest difference between a footprint's mean height and its street
_DOOR_STEP_COST = 2.0  # score per block of that difference (the building is cut in / raised)


def autoBuildingCount(area: Rect, requiredCount: int = 0) -> int:
    """Default village size: grows with the side of the area, capped for big maps.

    About 77 buildings for 256 x 256, 150 for 500 x 500, 300 (the cap) for 1000 x 1000.
    """
    side = float(np.sqrt(area.size.x * area.size.y))
    return int(np.clip(round(0.3 * side), requiredCount + 4, max(_MAX_AUTO_BUILDINGS, requiredCount)))


def planTown(
    catalog: dict[str, BuildingType],
    area: Rect,
    heightmap: np.ndarray,
    *,
    required: Sequence[str] = (),
    fill: Sequence[str] | None = None,
    upgrade: bool = True,
    upgradeShare: float = 0.5,
    maxBuildings: int | None = None,
    roadWidth: int = 3,
    margin: int = 2,
    plazaSize: int | None = None,
    spacing: int | None = None,
    branchChance: float = 0.85,
    maxSetback: int = 2,
    flatnessWeight: float = 3.0,
    requiredAnchorWeight: float = 2.0,
    stories: bool = True,
    seed: int | None = None,
    biomes: np.ndarray | None = None,
    water: np.ndarray | None = None,
    farmBelt: int | None = None,
    wallBelt: int | None = None,
    landWeight: float = 40.0,
    plazaAvoid: Sequence[tuple[int, int]] = (),
    allowMissing: bool = False,
    houseLimit: float = 2.0 / 3.0,
    tradeShare: float = 0.2,
    extraTrades: Sequence[str] | None = None,
) -> Blueprint:
    """Plan a town inside ``area`` (see the module docstring for the order).

    heightmap:    ``HEIGHTMAP_TYPE`` heights for ``area``, indexed ``[x - offset.x, z - offset.y]``.
    required:     functional types placed first, one each, at the plaza and the main streets;
                  missing one is an error.
    fill:         types placed in turns along the streets; None = every type in ``catalog``.
    upgrade:      mix in higher levels while filling (at most ``upgradeShare`` of each type).
    maxBuildings: stop at this many buildings; None = ``autoBuildingCount(area)``.
    roadWidth:    street width in cells.
    margin:       free cells kept between two buildings (a building may touch its street).
    plazaSize:    side of the square plaza; None = ``3 * roadWidth + 2``.
    spacing:      distance between parallel streets; None = room for two rows of the deepest
                  house that suits the biome at the plaza, back to back.
    branchChance: chance that each side street of the grid is grown (1.0 = full grid).
    maxSetback:   a house may stand up to this many cells back from its street, joined to it
                  by a short drive.
    requiredAnchorWeight: pull of each functional building to its point around the plaza.
    landWeight:   plaza choice: weight of the unusable share (water, reserved belts) within
                  ``_LAND_RADIUS`` cells, so the town starts where there is room to grow.
    plazaAvoid:   world XZ of plazas that already failed (``NoRoomError``); the plaza is put
                  at least ``_RETRY_DISTANCE`` cells from each.
    allowMissing: a required building with no room is left out (logged) instead of raising
                  ``NoRoomError``; another functional type that fits takes its place, not a house.
                  The first required one (the church) must always fit.
    houseLimit, tradeShare: while houses are more than ``houseLimit`` of all buildings, every
                  ``1 / tradeShare``-th house plot gets a functional building instead (2/3 and
                  1/5: the town is not only homes).
    extraTrades:  the functional types used for that, in turns; None = ``required`` without its
                  first (the church: one per town).
    seed:         random seed (None = different every run).
    biomes:       biome id per cell, same shape as ``heightmap`` (picks material variants).
    water:        True where the surface is water; no street or building goes there.
    farmBelt:     cells kept free around the town for farms (``Blueprint.farmZone``);
                  None = 6 % of the area side, 8..40.
    wallBelt:     cells kept free outside the farm belt for the city wall
                  (``Blueprint.wallZone``); None = 2 % of the area side, 8..12 (the wall itself
                  stands 5..6 cells outside the fields, see walls.py).
                  Streets and buildings stay at least ``farmBelt + wallBelt`` cells from the
                  area border, so both belts always fit around the town.
    """
    heights = np.asarray(heightmap).astype(np.int64)
    sizeX, sizeZ = heights.shape
    if (sizeX, sizeZ) != (area.size.x, area.size.y):
        msg = f"heightmap shape {heights.shape} does not match area size {tuple(area.size)}"
        raise ValueError(msg)
    if roadWidth < 1:
        msg = "roadWidth must be >= 1"
        raise ValueError(msg)
    if margin < 0 or maxSetback < 0:
        msg = "margin and maxSetback must be >= 0"
        raise ValueError(msg)
    if not 0.0 <= upgradeShare <= 1.0:
        msg = "upgradeShare must be between 0 and 1"
        raise ValueError(msg)
    if not 0.0 <= branchChance <= 1.0:
        msg = "branchChance must be between 0 and 1"
        raise ValueError(msg)
    fillTypes = list(catalog) if fill is None else list(fill)
    for name in [*required, *fillTypes]:
        if name not in catalog:
            msg = f"Unknown building type {name!r}; catalog has {sorted(catalog)}"
            raise ValueError(msg)
    for name, grid in (("biomes", biomes), ("water", water)):
        if grid is not None and np.shape(grid) != heights.shape:
            msg = f"{name} shape {np.shape(grid)} does not match heightmap shape {heights.shape}"
            raise ValueError(msg)
    if maxBuildings is None:
        maxBuildings = autoBuildingCount(area, len(required))
    if plazaSize is None:
        plazaSize = 3 * roadWidth + 2
    if plazaSize > min(sizeX, sizeZ) - 2 * roadWidth:
        msg = f"Area {area} is too small for a {plazaSize} x {plazaSize} plaza"
        raise ValueError(msg)

    rng = np.random.default_rng(seed)
    wet = np.zeros(heights.shape, dtype=bool) if water is None else np.asarray(water, dtype=bool)
    # Room kept free between the town and the area border for farms and the city wall.
    side = float(np.sqrt(sizeX * sizeZ))
    if farmBelt is None:
        farmBelt = int(np.clip(round(0.06 * side), 8, 40))
    if wallBelt is None:
        wallBelt = int(np.clip(round(0.02 * side), 8, 12))
    if farmBelt < 0 or wallBelt < 0:
        msg = "farmBelt and wallBelt must be >= 0"
        raise ValueError(msg)
    reserve = farmBelt + wallBelt
    blocked = wet.copy()  # no street or building here: water and the outer belts
    blocked[:reserve], blocked[sizeX - reserve:] = True, True
    blocked[:, :reserve], blocked[:, sizeZ - reserve:] = True, True
    heightsF = heights.astype(np.float64)
    h = _bandOffset(roadWidth)

    # ---- Material variants by biome (same rule as planVillage) ----------------------------
    biomeWood = (
        None if biomes is None
        else np.vectorize(lambda b: woodForBiome(b, default="oak"), otypes=[object])(biomes)
    )

    def options(name: str, level: int = 0, anyWood: bool = False) -> list[_Option]:
        """The variants of ``name`` at ``level``, each allowed where its wood suits the biome;
        ``anyWood``: every variant everywhere (it is then built in the local wood)."""
        variants = catalog[name].variants
        if biomeWood is None or len(variants) == 1 or anyWood:
            return [
                _Option(i, v.levels[level], None)
                for i, v in enumerate(variants) if level < len(v.levels)
            ]
        anyMatch = np.isin(biomeWood, [v.wood for v in variants])
        return [
            _Option(i, v.levels[level], (biomeWood == v.wood) | ~anyMatch)
            for i, v in enumerate(variants) if level < len(v.levels)
        ]

    def maxLevels(name: str) -> int:
        return max(len(v.levels) for v in catalog[name].variants)

    teller = StoryTeller(seed) if stories else None
    if teller is not None:  # fail before planning when a story file is broken
        for buildingType in catalog.values():
            for variant in buildingType.variants:
                for info in variant.levels:
                    teller.check(info.path, info.struct)

    # ---- State ------------------------------------------------------------------------------
    buildings = np.zeros(heights.shape, dtype=bool)  # footprints
    streets = np.zeros(heights.shape, dtype=bool)    # street centre lines
    drives = np.zeros(heights.shape, dtype=bool)     # centre lines of the drives to doors
    plaza = np.zeros(heights.shape, dtype=bool)
    entries: list[dict] = []

    # ---- 1. Plaza -----------------------------------------------------------------------------
    P = plazaSize
    count = P * P
    mean = _windowSums(heightsF, P, P) / count
    spread = np.sqrt(np.maximum(_windowSums(heightsF * heightsF, P, P) / count - mean * mean, 0.0))
    anyWet = _windowSums(blocked.astype(np.float64), P, P) > 0
    qx, qz = np.meshgrid(np.arange(spread.shape[0]), np.arange(spread.shape[1]), indexing="ij")
    centreDist = np.hypot(qx + P / 2.0 - sizeX / 2.0, qz + P / 2.0 - sizeZ / 2.0)
    # Room to grow: the share of unusable ground (water, crusts, the reserved belts, and
    # slopes too steep for a street) within _LAND_RADIUS of the plaza, so the town does not
    # start on a small island, nor on a flat hilltop that no street can leave.
    steep = np.zeros(heights.shape, dtype=bool)
    stepX = np.abs(np.diff(heights, axis=0)) > _MAX_STREET_STEP
    stepZ = np.abs(np.diff(heights, axis=1)) > _MAX_STREET_STEP
    steep[:-1] |= stepX
    steep[1:] |= stepX
    steep[:, :-1] |= stepZ
    steep[:, 1:] |= stepZ
    R = _LAND_RADIUS
    padded = np.pad((blocked | steep).astype(np.float64), R, constant_values=1.0)
    around = _windowSums(padded, 2 * R + 1, 2 * R + 1) / float((2 * R + 1) ** 2)  # [i, j]: centred on cell (i, j)
    wetAround = around[P // 2:P // 2 + spread.shape[0], P // 2:P // 2 + spread.shape[1]]
    # The way out: steep cells right around the plaza (``_EXIT_RING`` cells) stop the main
    # streets at once, so a flat hilltop with steep sides is a poor plaza.
    E = _EXIT_RING
    paddedSteep = np.pad(steep.astype(np.float64), E, constant_values=0.0)
    steepNear = _windowSums(paddedSteep, P + 2 * E, P + 2 * E) / float((P + 2 * E) ** 2)
    score = (
        flatnessWeight * spread + 0.25 * centreDist + landWeight * wetAround
        + _EXIT_WEIGHT * steepNear[:spread.shape[0], :spread.shape[1]]
    )
    for ax, az in plazaAvoid:  # earlier tries that left no room: start somewhere else
        score[np.hypot(qx + P / 2.0 - (ax - area.offset.x), qz + P / 2.0 - (az - area.offset.y)) < _RETRY_DISTANCE] = np.inf
    border = roadWidth
    score[anyWet] = np.inf
    score[:border], score[:, :border] = np.inf, np.inf
    score[sizeX - P - border + 1:], score[:, sizeZ - P - border + 1:] = np.inf, np.inf
    if not np.isfinite(score).any():
        msg = (
            f"Area {area} has no dry place for the plaza inside the farm and wall belts "
            f"({farmBelt} + {wallBelt} cells)"
        )
        raise ValueError(msg)
    px0, pz0 = np.unravel_index(int(np.argmin(score)), score.shape)
    px0, pz0 = int(px0), int(pz0)
    plaza[px0:px0 + P, pz0:pz0 + P] = True
    cx, cz = px0 + P // 2, pz0 + P // 2  # centre of the plaza = origin of the street grid
    # Cells whose road square lies inside the plaza: a building may face the plaza there.
    plazaFront = np.zeros(heights.shape, dtype=bool)
    plazaFront[px0 + h:px0 + P - (roadWidth - 1 - h), pz0 + h:pz0 + P - (roadWidth - 1 - h)] = True

    # ---- Placing buildings ------------------------------------------------------------------
    stats: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}

    def footprintStats(width: int, depth: int) -> tuple[np.ndarray, np.ndarray]:
        """Mean height and height spread of every width x depth footprint (cached)."""
        if (width, depth) not in stats:
            n = width * depth
            m = _windowSums(heightsF, width, depth) / n
            sq = _windowSums(heightsF * heightsF, width, depth) / n
            stats[width, depth] = (m, np.sqrt(np.maximum(sq - m * m, 0.0)))
        return stats[width, depth]

    def roadBand() -> np.ndarray:
        return _dilate(streets | drives, roadWidth) | plaza

    def choose(
        opts: list[_Option], anchor: tuple[float, float], anchorWeight: float,
        band: np.ndarray | None = None,
    ) -> tuple | None:
        """Best (score, option, px, pz, rotation, width, depth, direction, start, drive).

        band: road cells a footprint may not cover; None = every road.
        """
        if band is None:
            band = roadBand()
        front = streets | plazaFront
        padded = np.pad(buildings | blocked, margin).astype(np.float64)
        driveOk = _validCenters(buildings, roadWidth) & ~blocked & ~band
        best = None
        for option in opts:
            info = option.info
            for rotation in range(4):
                width, depth, direction, startX, startZ = _entranceLayout(info, rotation, roadWidth)
                if width > sizeX or depth > sizeZ:
                    continue
                dx, dz = _STEPS[DIRECTIONS.index(direction)]
                crowd = _windowSums(padded, width + 2 * margin, depth + 2 * margin)
                free = crowd[: sizeX - width + 1, : sizeZ - depth + 1] == 0
                onRoad = _windowSums(band.astype(np.float64), width, depth) > 0
                free &= ~onRoad
                fMean, fSpread = footprintStats(width, depth)
                bx, bz = np.nonzero(free)
                if option.allowed is not None:
                    keep = option.allowed[bx + width // 2, bz + depth // 2]
                    bx, bz = bx[keep], bz[keep]
                for setback in range(maxSetback + 1):
                    sx, sz = bx + startX, bz + startZ          # first cell in front of the door
                    fx, fz = sx + setback * dx, sz + setback * dz  # the street cell it joins
                    keep = (fx >= 0) & (fx < sizeX) & (fz >= 0) & (fz < sizeZ)
                    keep &= (sx >= 0) & (sx < sizeX) & (sz >= 0) & (sz < sizeZ)
                    cbx, cbz, csx, csz, cfx, cfz = bx[keep], bz[keep], sx[keep], sz[keep], fx[keep], fz[keep]
                    keep = front[cfx, cfz]
                    for step in range(setback):  # the drive itself must be open ground
                        keep &= driveOk[csx + step * dx, csz + step * dz]
                    step = np.abs(fMean[cbx, cbz] - heightsF[cfx, cfz])
                    keep &= step <= _MAX_DOOR_STEP
                    if not keep.any():
                        continue
                    cbx, cbz, csx, csz, step = cbx[keep], cbz[keep], csx[keep], csz[keep], step[keep]
                    s = (
                        flatnessWeight * fSpread[cbx, cbz]
                        + _DOOR_STEP_COST * step
                        + anchorWeight * np.hypot(
                            cbx + width / 2.0 - anchor[0], cbz + depth / 2.0 - anchor[1],
                        )
                        + 0.5 * setback
                        + rng.uniform(0.0, 2.0, len(cbx))
                    )
                    i = int(np.argmin(s))
                    if best is None or s[i] < best[0]:
                        best = (
                            float(s[i]), option, int(cbx[i]), int(cbz[i]), rotation, width,
                            depth, direction, (int(csx[i]), int(csz[i])), setback, (dx, dz),
                        )
        return best

    def place(
        name: str, level: int, opts: list[_Option], anchor, anchorWeight: float,
        overSideStreets: bool = False, swapWood: bool = False,
    ) -> bool:
        """Place the best option; with ``overSideStreets`` it may take the room of side streets,
        which are then cut back (main streets, drives and the plaza always stay).
        ``swapWood``: build it in the local wood, not in its variant's own."""
        if not opts:
            return False
        band = _dilate(mainMask | drives, roadWidth) | plaza if overSideStreets else None
        found = choose(opts, anchor, anchorWeight, band)
        if found is None:
            return False
        _, option, bx, bz, rotation, width, depth, direction, start, setback, (dx, dz) = found
        if overSideStreets:
            before = streets.copy()
            footprint = np.zeros(heights.shape, dtype=bool)
            footprint[bx:bx + width, bz:bz + depth] = True
            streets[_dilate(footprint, 2 * h + 3) & ~mainMask] = False
            dropDisconnectedStreets()
            front = (start[0] + setback * dx, start[1] + setback * dz)
            keptFronts = all(streets[f] or plazaFront[f] for f in [*(e["front"] for e in entries), front])
            if not keptFronts:  # it would cut another building off its street: undo
                streets[:] = before
                return False
        buildings[bx:bx + width, bz:bz + depth] = True
        for step in range(setback):
            drives[start[0] + step * dx, start[1] + step * dz] = True
        entries.append(dict(
            typeName=name, variant=option.variant, level=level, info=option.info, px=bx, pz=bz,
            rotation=rotation, width=width, depth=depth, direction=direction, start=start,
            swapWood=swapWood, front=(start[0] + setback * dx, start[1] + setback * dz),
            # The floor is level with the street at the door, so the door is never a climb.
            baseY=int(heights[start[0] + setback * dx, start[1] + setback * dz]),
        ))
        return True

    # ---- Streets ------------------------------------------------------------------------------
    walkable = np.ones(heights.shape, dtype=bool)

    def refreshWalkable() -> None:
        """A street square must stay inside the area, off water and clear of buildings."""
        nonlocal walkable
        grown = _dilate(buildings, 3)  # one free cell between a street and a building
        walkable = _validCenters(grown | blocked, roadWidth)

    def stepStatus(x: int, z: int, d: int, own: set[tuple[int, int]], minGap: int) -> str:
        """Can a street go one cell from (x, z) in direction d?

        "ok", "join" (the next cell is another street or the plaza: connect and stop),
        "stop" (border, or running alongside another street) or "blocked" (a slope, water or
        a building ahead: a detour may get around it).
        """
        dx, dz = _STEPS[d]
        sideX, sideZ = -dz, dx
        nx, nz = x + dx, z + dz
        if not (0 <= nx < sizeX and 0 <= nz < sizeZ):
            return "stop"
        if (streets[nx, nz] or plaza[nx, nz]) and (nx, nz) not in own:
            return "join"
        if not walkable[nx, nz] or abs(int(heights[nx, nz]) - int(heights[x, z])) > _MAX_STREET_STEP:
            return "blocked"
        # Another street running alongside: touching it, or so close that the strip between
        # the two could not hold a row of houses.
        for offset in range(1, minGap + 1):
            for sign in (1, -1):
                ax, az = nx + sign * offset * sideX, nz + sign * offset * sideZ
                if (
                    0 <= ax < sizeX and 0 <= az < sizeZ and (ax, az) not in own
                    and (streets[ax, az] or plaza[ax, az])
                ):
                    return "stop"
        return "ok"

    def walk(x: int, z: int, d: int, minGap: int, maxDetours: int = 2) -> list[tuple[int, int, int]]:
        """Grow a street from (x, z) in direction d: straight, with right-angle detours of a
        few cells around a slope or an obstacle. Returns the new cells as (x, z, direction)."""
        cells: list[tuple[int, int, int]] = []
        own: set[tuple[int, int]] = {(x, z)}
        detours = 0
        while True:
            status = stepStatus(x, z, d, own, minGap)
            if status == "ok":
                dx, dz = _STEPS[d]
                x, z = x + dx, z + dz
                streets[x, z] = True
                own.add((x, z))
                cells.append((x, z, d))
                continue
            if status != "blocked" or detours >= maxDetours:
                break
            # Detour: turn left or right for 2..6 cells, then carry on in the old direction.
            found = None
            for turn in rng.permutation([1, 3]):
                side = (d + int(turn)) % 4
                tx, tz, trial = x, z, []
                tried = set(own)
                for _ in range(6):
                    if stepStatus(tx, tz, side, tried, minGap) != "ok":
                        break
                    sdx, sdz = _STEPS[side]
                    tx, tz = tx + sdx, tz + sdz
                    trial.append((tx, tz, side))
                    tried.add((tx, tz))
                    if len(trial) >= 2 and stepStatus(tx, tz, d, tried, minGap) == "ok":
                        found = trial
                        break
                if found:
                    break
            if not found:
                break
            detours += 1
            for tx, tz, side in found:
                streets[tx, tz] = True
                own.add((tx, tz))
            cells += found
            x, z = found[-1][0], found[-1][1]
        return cells

    # 2. Main streets from the middle of each plaza side.
    refreshWalkable()
    starts = {
        "south": (cx, pz0 + P - 1), "north": (cx, pz0),
        "east": (px0 + P - 1, cz), "west": (px0, cz),
    }
    mainStreets = [
        walk(x, z, DIRECTIONS.index(direction), roadWidth) for direction, (x, z) in starts.items()
    ]
    mainMask = streets.copy()

    def dropDisconnectedStreets() -> None:
        """Remove street cells no longer connected to the plaza."""
        reached = plaza.copy()
        queue = deque(zip(*np.nonzero(plaza)))
        while queue:
            x, z = queue.popleft()
            for ddx, ddz in _STEPS:
                nx, nz = x + ddx, z + ddz
                if 0 <= nx < sizeX and 0 <= nz < sizeZ and streets[nx, nz] and not reached[nx, nz]:
                    reached[nx, nz] = True
                    queue.append((nx, nz))
        streets[~reached] = False

    # ---- 3. Functional buildings around the plaza ---------------------------------------------
    deepest = []
    for name in fillTypes:
        for level in range(maxLevels(name)):
            for option in options(name, level):
                if option.allowed is None or option.allowed[cx, cz]:
                    e = option.info.entrance
                    deepest.append(option.info.size.z if e.direction in ("north", "south") else option.info.size.x)
    if spacing is None:
        spacing = roadWidth + 2 * (max(deepest, default=12) + 1) + margin + 2
    ringRadius = 1.2 * spacing
    angle0 = rng.uniform(0.0, 2.0 * np.pi)
    pending = list(required)
    for i, name in enumerate(required):
        if i == 0:
            anchor = (cx + 0.5, cz + 0.5)  # the first one (the church) right at the plaza
        else:
            angle = angle0 + 2.0 * np.pi * (i - 1) / max(1, len(required) - 1)
            anchor = (cx + ringRadius * np.cos(angle), cz + ringRadius * np.sin(angle))
        if place(name, 0, options(name), anchor, requiredAnchorWeight):
            pending.remove(name)

    # ---- 4. Side streets ----------------------------------------------------------------------
    refreshWalkable()

    def spawnPoints(cells: list[tuple[int, int, int]]) -> list[tuple[int, int, int]]:
        """Where side streets branch off a street: (x, z, direction of the side street).

        Each street draws its own, uneven intervals (0.8 .. 1.3 x ``spacing``), so the
        streets do not line up into a grid and most junctions are T-shaped.
        """
        points = []
        countdown = rng.uniform(0.5, 1.0) * spacing
        for x, z, d in cells:
            countdown -= 1
            if countdown > 0:
                continue
            countdown = rng.uniform(0.8, 1.3) * spacing
            for turn in (1, 3):
                if rng.uniform() < branchChance:
                    points.append((x, z, (d + turn) % 4))
        return points

    minGap = max(roadWidth, spacing // 2)
    frontier = [p for cells in mainStreets for p in spawnPoints(cells)]
    for _ in range(3):  # side streets, their side streets, and so on
        frontier.sort(key=lambda p: abs(p[0] - cx) + abs(p[1] - cz))
        nextFrontier = []
        for x, z, d in frontier:
            if streets[x, z]:  # the street it grows from may have been cut back
                nextFrontier += spawnPoints(walk(x, z, d, minGap))
        frontier = nextFrontier

    # Functional buildings that found no spot at the plaza try again along the side streets,
    # and then (big ones do not fit between two side streets) in place of some side streets.
    for name in list(pending):
        if place(name, 0, options(name), (cx + 0.5, cz + 0.5), requiredAnchorWeight):
            pending.remove(name)
    for name in list(pending):
        if place(name, 0, options(name), (cx + 0.5, cz + 0.5), requiredAnchorWeight, overSideStreets=True):
            logger.info("Town: %s took the place of some side streets", name)
            pending.remove(name)
    if pending and (not allowMissing or (required and required[0] in pending)):
        msg = f"Area {area} has no room along its streets for the required buildings: {pending}"
        raise NoRoomError(msg, (area.offset.x + cx, area.offset.y + cz), pending)
    for name in pending:
        # Left out (allowMissing): another functional building takes its place, not a house.
        stand = next((
            other for other in sorted(
                (n for n in required[1:] if n not in pending),
                key=lambda n: min(o.info.size.x * o.info.size.z for o in options(n)),
            )
            if place(other, 0, options(other), (cx + 0.5, cz + 0.5), requiredAnchorWeight, overSideStreets=True)
        ), None)
        logger.warning(
            "Town: no room for the %s anywhere; %s", name,
            f"a second {stand} stands in for it" if stand else "nothing else fits in its place",
        )

    # ---- 5. Houses from the plaza outwards -------------------------------------------------
    def counts(name: str) -> tuple[int, int]:
        own = [e for e in entries if e["typeName"] == name]
        return len(own), sum(e["level"] > 0 for e in own)

    centre = (cx + 0.5, cz + 0.5)
    active = list(fillTypes)
    trades = [n for n in (required[1:] if extraTrades is None else extraTrades) if n in catalog]
    houseTypes = set(fillTypes) - set(required) - set(trades)
    converted = 0  # house plots given to a functional building
    misses: dict[str, int] = {}

    def placeLevel(name: str, anchor, anchorWeight: float) -> bool:
        """Place ``name``, upgraded while its upgraded share stays within ``upgradeShare``."""
        total, upgraded = counts(name)
        if (
            upgrade and maxLevels(name) > 1 and upgraded + 1 <= upgradeShare * (total + 1)
            and place(name, 1, options(name, 1), anchor, anchorWeight)
        ):
            return True
        return place(name, 0, options(name), anchor, anchorWeight)

    while active and len(entries) < maxBuildings:
        for name in list(active):
            if len(entries) >= maxBuildings:
                break
            houses = sum(e["typeName"] in houseTypes for e in entries)
            # The trade with the fewest buildings so far, so a small one does not take every plot.
            trade = min(trades, key=lambda t: (counts(t)[0], trades.index(t))) if trades else None
            if (
                trade is not None and name in houseTypes and houses > houseLimit * len(entries)
                and converted < tradeShare * (houses + converted + 1)
                # Beyond this many of the same trade the plot stays a house: nine smithies in
                # one village would be silly.
                and counts(trade)[0] < 2 + houses // _HOUSES_PER_TRADE
            ):
                # This house plot goes to a functional building.
                if placeLevel(trade, centre, 1.0):
                    converted += 1
                    continue
                misses[trade] = misses.get(trade, 0) + 1
                if misses[trade] >= _TRADE_MISSES:
                    trades.remove(trade)  # no room left for one more of these
                continue
            total, upgraded = counts(name)
            if (
                upgrade and maxLevels(name) > 1
                and upgraded + 1 <= upgradeShare * (total + 1)
                and place(name, 1, options(name, 1), centre, 1.0)
            ):
                continue
            if place(name, 0, options(name), centre, 1.0):
                continue
            # The variant of this biome fits nowhere any more (a big one on hilly ground):
            # another variant, built in the local wood, so the town still gets its homes.
            if not place(name, 0, options(name, anyWood=True), centre, 1.0, swapWood=True):
                active.remove(name)
    if len(entries) < maxBuildings:
        logger.info("Town: %d of %d buildings fit along the streets", len(entries), maxBuildings)
    if converted:
        logger.info("Town: %d house plots went to functional buildings", converted)

    # ---- 6. Keep only the streets that lead from the plaza to a door -------------------------
    network = streets | drives | plaza
    cost, pred = _roadCostField(~network, plaza, heights, 4.0, 0.0)
    kept = np.zeros(heights.shape, dtype=bool)
    for e in entries:
        sx, sz = e["start"]
        d = int(cost[sx, sz].argmin())
        if not np.isfinite(cost[sx, sz, d]):
            msg = f"Internal error: door at {e['start']} is not connected to the plaza"
            raise RuntimeError(msg)
        for cell in _tracePath(pred, sx, sz, d):
            kept[cell] = True
    kept &= ~plaza

    # ---- Result -------------------------------------------------------------------------------
    offset = area.offset
    blueprint = Blueprint(area, heights, roadWidth, farmBelt=farmBelt, wallBelt=wallBelt)
    used = buildings | _dilate(kept, roadWidth) | plaza
    ux, uz = np.nonzero(used)
    blueprint.townBounds = Rect(
        ivec2(offset.x + int(ux.min()), offset.y + int(uz.min())),
        ivec2(int(ux.max() - ux.min()) + 1, int(uz.max() - uz.min()) + 1),
    )
    blueprint.squares.append(Rect(ivec2(offset.x + px0, offset.y + pz0), ivec2(P, P)))
    for e in entries:
        mid = (e["px"] + e["width"] // 2, e["pz"] + e["depth"] // 2)
        variants = catalog[e["typeName"]].variants
        info = e["info"]
        blueprint.placements.append(Placement(
            typeName=e["typeName"],
            variant=variants[e["variant"]].name,
            level=e["level"],
            info=info,
            # Its floor is level with the street in front of the door (a slope is cut into or
            # filled under, see buildFromNBT's foundation); its own ground layers replace the
            # terrain surface.
            position=ivec3(offset.x + e["px"], e["baseY"] - info.groundLayers, offset.y + e["pz"]),
            rotation=e["rotation"],
            footprint=Rect(ivec2(offset.x + e["px"], offset.y + e["pz"]), ivec2(e["width"], e["depth"])),
            entranceDirection=e["direction"],
            roadStart=ivec2(offset.x + e["start"][0], offset.y + e["start"][1]),
            biome=None if biomes is None else str(biomes[mid]),
            keepWood=len(variants) > 1 and not e["swapWood"],
            book=teller.bookFor(info.path, info.struct, doorChestSpot(info)) if teller is not None else None,
        ))
    for points in _straightRuns(kept):
        blueprint.roads.append(Road(tuple(ivec2(offset.x + x, offset.y + z) for x, z in points)))
    return blueprint


def _straightRuns(mask: np.ndarray) -> list[list[tuple[int, int]]]:
    """Cover every True cell with straight runs (end points only), along x and along z."""
    runs = []
    covered = np.zeros(mask.shape, dtype=bool)
    for axis in (0, 1):
        view = mask if axis == 0 else mask.T
        for line in range(view.shape[1]):
            column = view[:, line]
            i = 0
            while i < len(column):
                if not column[i]:
                    i += 1
                    continue
                j = i
                while j + 1 < len(column) and column[j + 1]:
                    j += 1
                if j > i:
                    a, b = ((i, line), (j, line)) if axis == 0 else ((line, i), (line, j))
                    runs.append([a, b])
                    if axis == 0:
                        covered[i:j + 1, line] = True
                    else:
                        covered[line, i:j + 1] = True
                i = j + 1
    for x, z in zip(*np.nonzero(mask & ~covered)):
        runs.append([(int(x), int(z))])
    return runs


def planTownInWorld(
    editor: Editor,
    paths: Sequence[str | Path],
    area: Rect | None = None,
    worldSlice=None,
    **kwargs,
) -> Blueprint:
    """Load the structures and the terrain, then ``planTown``.

    area: XZ rectangle to stay in; None uses the in-game build area (``/buildarea``).
    The ground is read under trees (``terrain.groundHeights``), so a forest does not count as
    a field of tall pillars, and water is read from the surface blocks. Cells whose surface
    is a thin crust over a cave (``terrain.hollowGround``) are kept free like water too; the
    blueprint keeps the two apart (``water`` and ``hollow``).
    """
    if area is None:
        area = editor.getBuildArea().toRect()
    catalog = loadCatalog(paths)
    if worldSlice is None:
        worldSlice = editor.loadWorldSlice(area)
    heightmap = worldSlice.heightmaps[HEIGHTMAP_TYPE]
    ground, water = groundHeights(worldSlice, area, heightmap)
    # Thin crusts over caves are kept free like water: no house, street or field stands on
    # them (the wall crosses them on a foundation, see walls.py).
    hollow = hollowGround(worldSlice, area, ground) & ~water
    biomes = _surfaceBiomes(worldSlice, area, ground)
    tried: list[tuple[int, int]] = list(kwargs.pop("plazaAvoid", ()))
    # A fixed seed for all tries, so the best failed try can be planned again exactly.
    seed = kwargs.pop("seed", None)
    if seed is None:
        seed = int(np.random.default_rng().integers(2**31))
    required = list(kwargs.get("required", ()))
    blueprint = None
    best: tuple[int, list[tuple[int, int]]] | None = None  # (missing count, plazaAvoid of that try)
    for attempt in range(_PLAZA_TRIES):
        avoid = list(tried)
        try:
            blueprint = planTown(
                catalog, area, ground, biomes=biomes, water=water | hollow, plazaAvoid=avoid,
                seed=seed, **kwargs,
            )
            break
        except NoRoomError as error:
            # Not swallowed: a new plaza is tried, and the best try is planned again below.
            logger.warning("Town: try %d, %s; trying another plaza", attempt + 1, error)
            tried.append(error.plaza)
            if not (required and required[0] in error.missing):
                if best is None or len(error.missing) < best[0]:
                    best = (len(error.missing), avoid)
            last = error
    if blueprint is None:
        if best is None:  # the first required building (the church) fit nowhere
            raise last
        # The try that missed the fewest required buildings, now without them (another
        # functional building takes their place, see planTown's allowMissing).
        blueprint = planTown(
            catalog, area, ground, biomes=biomes, water=water | hollow, plazaAvoid=best[1],
            seed=seed, allowMissing=True, **kwargs,
        )
    blueprint.water = water
    blueprint.hollow = hollow
    return blueprint


# Game rules that keep the finished town as it was built while the judges walk through it.
_SAFETY_RULES = (
    (("mob_griefing", "false"), ("mobGriefing", "false")),                       # creepers, endermen
    (("fire_spread_radius_around_player", "0"), ("doFireTick", "false")),        # lightning fires
)


def _gameRule(host: str, rule: str, value: str | None = None) -> str | None:
    """Set (when ``value`` is given) and then read a game rule; None when it does not exist.

    The command's own status cannot be trusted here: setting a rule to false/0 returns 0,
    which the HTTP interface reports as a failure. So the rule is read back instead.
    """
    if value is not None:
        requests.post(f"{host}/commands", data=f"gamerule {rule} {value}", timeout=10).raise_for_status()
    response = requests.post(f"{host}/commands", data=f"gamerule {rule}", timeout=10)
    response.raise_for_status()
    query = response.json()[0].get("data", {}).get("commands.gamerule.query")
    return None if not query else str(query[1])


def setSafetyRules(host: str = "http://localhost:9000") -> None:
    """Turn off mob griefing and fire spread (1.21.11 names first, older names as fallback)."""
    for attempts in _SAFETY_RULES:
        tried = []
        for rule, value in attempts:
            if _gameRule(host, rule) is None:
                tried.append(rule)
                continue  # this name does not exist in this version
            got = _gameRule(host, rule, value)
            if got != value:
                msg = f"Game rule {rule} is {got} after setting it to {value}"
                raise RuntimeError(msg)
            break
        else:
            msg = f"None of the game rules {tried} exist in this Minecraft version"
            raise RuntimeError(msg)


class _ServerErrors(logging.Handler):
    """Collects the errors gdpc only logs (e.g. an unknown block id), so they are not lost."""

    def __init__(self) -> None:
        super().__init__(logging.ERROR)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage())


# Building speed measured on GDMC-HTTP (2026-12-25): 77 buildings in about 18 s, 300 in 67 s.
_BUILD_SECONDS_PER_BUILDING = 0.3
_TIME_MARGIN = 0.9  # leave the wall out when the run would pass this share of the time limit


class _Timer:
    def __init__(self) -> None:
        self.last = time.perf_counter()

    def lap(self, what: str) -> None:
        now = time.perf_counter()
        logger.info("Town: %s took %.1fs", what, now - self.last)
        self.last = now


def buildTown(
    editor: Editor,
    paths: Sequence[str | Path],
    area: Rect | None = None,
    seed: int | None = None,
    amenities: bool = True,
    safetyRules: bool = True,
    timeLimit: float | None = 600.0,
    **kwargs,
) -> tuple[Blueprint, Amenities | None]:
    """Plan and build a whole town: trees cleared, buildings, roads, well, lanterns, fields.

    timeLimit: seconds the whole run should stay within (the competition asks for about ten
    minutes). When planning has taken so long that building everything would not fit
    (``_BUILD_SECONDS_PER_BUILDING`` per building, against ``_TIME_MARGIN`` of the limit), the
    city wall is left out and the fields go to the farm belt instead. None = no limit.
    kwargs go to ``planTown``. Returns the blueprint and the amenities (None when off).
    """
    if area is None:
        area = editor.getBuildArea().toRect()
    errors = _ServerErrors()
    logging.getLogger("gdpc.editor").addHandler(errors)
    try:
        timer = _Timer()
        started = time.perf_counter()
        if safetyRules:
            setSafetyRules(editor.host)
        worldSlice = editor.loadWorldSlice(area)
        timer.lap("load terrain")
        blueprint = planTownInWorld(editor, paths, area, worldSlice=worldSlice, seed=seed, **kwargs)
        unusable = None
        if blueprint.water is not None:
            unusable = blueprint.water | (blueprint.hollow if blueprint.hollow is not None else False)
        walls = True
        if timeLimit is not None:
            expected = time.perf_counter() - started + _BUILD_SECONDS_PER_BUILDING * len(blueprint.placements)
            if expected > _TIME_MARGIN * timeLimit:
                walls = False
                logger.warning(
                    "Town: about %.0fs needed of %.0fs; the city wall is left out to save time",
                    expected, timeLimit,
                )
        extras = planAmenities(blueprint, seed, unusable, walls=walls) if amenities else None
        timer.lap("plan")

        # Trees out of the way first: whole trees, so no trunk or canopy is cut in half.
        tall: set[tuple[int, int]] = set()
        for p in blueprint.placements:
            fp = p.footprint
            tall.update(
                (x, z)
                for x in range(fp.offset.x - 1, fp.offset.x + fp.size.x + 1)
                for z in range(fp.offset.y - 1, fp.offset.y + fp.size.y + 1)
            )
        low: set[tuple[int, int]] = set(blueprint.roadCells())
        if extras is not None:
            low.update((lamp.position.x, lamp.position.z) for lamp in extras.lamps)
            if extras.wall is not None:
                tall.update(extras.wall.cells)
                for tx, tz in extras.wall.towers:
                    tall.update((x, z) for x in range(tx - 2, tx + 3) for z in range(tz - 2, tz + 3))
            low.update((garden.x, garden.z) for garden in extras.gardens)
            low.update((sign.position.x, sign.position.z) for sign in extras.signs)
            low.update(extras.tracks)
            for f in extras.fields:
                low.update(
                    (x, z)
                    for x in range(f.rect.offset.x, f.rect.offset.x + f.rect.size.x)
                    for z in range(f.rect.offset.y, f.rect.offset.y + f.rect.size.y)
                )
        ground = np.asarray(blueprint.heightmap)
        removed = clearTrees(editor, worldSlice, area, ground, tall, headroom=32, trim=False)
        removed += clearTrees(editor, worldSlice, area, ground, low - tall, headroom=4)
        editor.flushBuffer()
        timer.lap(f"clear trees ({removed} blocks)")

        buildBlueprint(
            editor, blueprint, replace=weatherer(seed),
            foundation="minecraft:dirt", foundationSurface="minecraft:grass_block",
        )
        editor.flushBuffer()
        timer.lap("buildings and roads")
        if extras is not None:
            buildAmenities(editor, blueprint, extras, worldSlice)
        editor.flushBuffer()
        timer.lap("well, lanterns, fields, pastures, signs, wall, gardens")
    finally:
        logging.getLogger("gdpc.editor").removeHandler(errors)
    if errors.messages:
        msg = f"Minecraft rejected {len(errors.messages)} block placements, e.g.: {errors.messages[0]}"
        raise RuntimeError(msg)
    return blueprint, extras
