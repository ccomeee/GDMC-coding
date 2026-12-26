"""Village blueprint: decide where each structure goes and connect the entrances with roads.

Rules
-----
* Every road starts at the cell in front of a structure's entrance (door or outer-fence
  opening, see ``nbt_builder.findEntranceNBT``).
* Roads only run straight along x or z and turn at right angles.
* Everything stays inside ``area`` (an XZ ``Rect``). When no area is given, the build area
  set in game with ``/buildarea`` is used, so a tighter limit can be passed in later.
* Roads are ``roadWidth`` cells wide (default 3).

Building types and levels
-------------------------
Each folder is one variant, and the number at the end of a file name is its level:
``building/smith/smith_1.nbt`` and ``smith_2.nbt`` are levels 1 and 2, level 2 being an
upgrade of level 1. Folders whose names only differ in a trailing number are material
variants of one building type: ``chalet1`` (oak) and ``chalet2`` (spruce) are both
``chalet`` and never upgrade into each other.

Biomes: each variant's main wood is detected from its blocks. Where the biome calls for a
wood (``woodForBiome``, oak by default) only the variants made of that wood are placed; if no
variant matches, any variant may go there. A chosen variant keeps its own wood when built;
types with a single variant get their wood swapped to the local biome's wood instead.

Planning order (more buildings first, upgrades only with the space left over):
1. Required (functional) types: one of each, lowest level, each pulled towards its own point
   spread around the centre (``requiredSpread``). Missing one is an error.
2. Fill: the ``fill`` types take turns until nothing fits any more. Every other building of
   a type that has a level 2 tries it first (``upgradeShare``), so levels are mixed.
3. Upgrade: each building is swapped for its next level when that fits without moving any
   other building, so the building count never drops. Repeated until nothing changes; at
   most ``upgradeShare`` of each type's buildings end up above level 1.

Height: bottom layers that are mostly ground blocks (grass, dirt, ...; see
``nbt_builder.groundLayersNBT``) replace the terrain surface; everything above stands on the
terrain. A structure whose bottom layer is a floor is not sunk into the ground.

Planning is pure data and does not touch the world; ``buildBlueprint`` places the
structures with nbt_builder and then lays the roads.

Example
-------
    from gdpc import Editor
    from blueprint import buildBlueprint, planVillageInWorld, renderAscii

    editor = Editor(buffering=True)
    plan = planVillageInWorld(editor, paths, required=["church", "bakery", "smith"])
    print(renderAscii(plan))
    buildBlueprint(editor, plan)
"""

from __future__ import annotations

import heapq
import logging
import re
from collections import deque
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from gdpc import Block, Editor
from gdpc.transform import Transform
from gdpc.vector_tools import Rect, ivec2, ivec3
from nbt import nbt

from nbt_builder import (
    DIRECTIONS,
    Entrance,
    buildFromNBT,
    dominantWoodNBT,
    findEntranceNBT,
    groundLayersNBT,
    iterBlocksNBT,
    getStructureSizeNBT,
    loadStructureNBT,
    placementSettings,
    woodForBiome,
)
from nbt_builder.nbt_builder import (
    _DIRECTION_VECTORS,
    AIR_BLOCKS,
    STRUCTURE_VOID,
    _placementTransform,
)
from story import Book, StoryTeller

__all__ = [
    "Blueprint",
    "BuildingType",
    "Placement",
    "Road",
    "StructureInfo",
    "buildBlueprint",
    "loadCatalog",
    "loadStructureInfo",
    "planVillage",
    "planVillageInWorld",
    "renderAscii",
]

logger = logging.getLogger(__name__)

HEIGHTMAP_TYPE = "MOTION_BLOCKING_NO_LEAVES"
_STEPS = [{"south": (0, 1), "west": (-1, 0), "north": (0, -1), "east": (1, 0)}[d] for d in DIRECTIONS]
_LEVEL_NUMBER = re.compile(r"_(?P<level>\d+)$")
_VARIANT_NUMBER = re.compile(r"\d+$")
_EXTRA_CANDIDATES = 2000  # spread-out extra spots checked when the best ones all fail


# ---- Data ---------------------------------------------------------------------------------

@dataclass(frozen=True)
class StructureInfo:
    """A loaded structure together with its entrance."""

    path: Path
    struct: nbt.NBTFile
    size: ivec3
    entrance: Entrance
    groundLayers: int  # bottom layers that are its own ground (go below the terrain surface)


@dataclass(frozen=True)
class Variant:
    """One folder: a material variant; ``levels[0]`` is level 1, each next one an upgrade."""

    name: str                # folder name, e.g. "chalet2"
    wood: str | None         # main wood of its level 1, e.g. "spruce"
    levels: tuple[StructureInfo, ...]


@dataclass(frozen=True)
class BuildingType:
    """One kind of building, e.g. "chalet", made of one or more material variants."""

    name: str
    variants: tuple[Variant, ...]


@dataclass(frozen=True)
class Placement:
    """Where one structure goes. ``footprint`` and ``roadStart`` are world XZ coordinates."""

    typeName: str
    variant: str             # folder name of the chosen material variant
    level: int               # index into Variant.levels
    info: StructureInfo
    position: ivec3          # minimum corner in world coordinates (input of buildFromNBT)
    rotation: int
    footprint: Rect
    entranceDirection: str   # direction the entrance faces after rotation
    roadStart: ivec2         # first road cell, right in front of the entrance
    biome: str | None        # biome at the footprint centre (None when unknown)
    keepWood: bool           # chosen among material variants: do not swap its wood
    book: Book | None = None # story book put into one of its chests (see story/)
    unfinished: bool = False # still being built: only its lower layers are placed

    @property
    def unfinishedLayer(self) -> int:
        """Highest relative layer built when ``unfinished``: its ground plus 40 % of the rest."""
        rest = self.info.size.y - self.info.groundLayers
        return self.info.groundLayers + max(1, int(0.4 * rest))


@dataclass(frozen=True)
class Road:
    """A road centre line as corner points: consecutive points share x or z (straight + 90°
    turns). The road itself is ``Blueprint.roadWidth`` cells wide around this line."""

    points: tuple[ivec2, ...]

    def cells(self) -> Iterator[ivec2]:
        """Yield every centre-line cell from the first point to the last."""
        yield self.points[0]
        for a, b in zip(self.points, self.points[1:]):
            dx = (b.x > a.x) - (b.x < a.x)
            dz = (b.y > a.y) - (b.y < a.y)
            cell = a
            while cell != b:
                cell = ivec2(cell.x + dx, cell.y + dz)
                yield cell


@dataclass
class Blueprint:
    """Result of ``planVillage``. ``heightmap`` is indexed ``[x - area.offset.x, z - area.offset.y]``."""

    area: Rect
    heightmap: np.ndarray
    roadWidth: int = 1
    placements: list[Placement] = field(default_factory=list)
    roads: list[Road] = field(default_factory=list)
    squares: list[Rect] = field(default_factory=list)  # paved areas (e.g. the plaza), world XZ
    townBounds: Rect | None = None  # world XZ box around every building and road (planTown)
    farmBelt: int = 0               # free ring around townBounds kept for farms
    wallBelt: int = 0               # free ring outside the farm belt kept for the city wall
    water: np.ndarray | None = None  # True where the surface is water, indexed like heightmap
    hollow: np.ndarray | None = None  # True where the surface is a thin crust over a cave or water

    @property
    def farmZone(self) -> Rect | None:
        """Outer edge of the farm belt: farms go inside it but outside ``townBounds``."""
        return None if self.townBounds is None else _grow(self.townBounds, self.farmBelt)

    @property
    def wallZone(self) -> Rect | None:
        """Outer edge of the wall belt: the wall goes inside it but outside ``farmZone``."""
        return None if self.townBounds is None else _grow(self.townBounds, self.farmBelt + self.wallBelt)

    def roadCells(self) -> set[tuple[int, int]]:
        """Every world ``(x, z)`` covered by a road (with its full width) or a square."""
        cells = {
            cell
            for road in self.roads
            for centre in road.cells()
            for cell in _stamp(centre.x, centre.y, self.roadWidth)
        }
        for square in self.squares:
            cells.update(
                (x, z)
                for x in range(square.offset.x, square.offset.x + square.size.x)
                for z in range(square.offset.y, square.offset.y + square.size.y)
            )
        return cells

    @property
    def roadCellCount(self) -> int:
        """Number of distinct road cells (full width; shared junction cells counted once)."""
        return len(self.roadCells())


def _grow(rect: Rect, cells: int) -> Rect:
    """``rect`` with ``cells`` added on every side."""
    return Rect(rect.offset - ivec2(cells, cells), rect.size + ivec2(2 * cells, 2 * cells))


def loadStructureInfo(path: str | Path) -> StructureInfo:
    """Load a structure and find its entrance; raises if it has none (it could not get a road)."""
    path = Path(path)
    struct = loadStructureNBT(path)
    entrance = findEntranceNBT(struct)
    if entrance is None:
        msg = f"{path}: no door or fence opening found, so no road can start at its entrance"
        raise ValueError(msg)
    return StructureInfo(
        path, struct, getStructureSizeNBT(struct), entrance, groundLayersNBT(struct),
    )


def loadCatalog(paths: Sequence[str | Path]) -> dict[str, BuildingType]:
    """Group structure files: one variant per folder, variants grouped into building types.

    The ``_<number>`` at the end of a file name is its level (no number = level 1). Folders
    named alike up to a trailing number (``chalet1``, ``chalet2``) are variants of one type.
    """
    grouped: dict[str, dict[int, StructureInfo]] = {}
    folders: dict[str, Path] = {}
    for path in map(Path, paths):
        name = path.parent.name
        if folders.setdefault(name, path.parent.resolve()) != path.parent.resolve():
            msg = f"Two folders are both named {name!r}: {folders[name]} and {path.parent}"
            raise ValueError(msg)
        match = _LEVEL_NUMBER.search(path.stem)
        level = int(match["level"]) if match else 1
        levels = grouped.setdefault(name, {})
        if level in levels:
            msg = f"Two files for {name} level {level}: {levels[level].path} and {path}"
            raise ValueError(msg)
        levels[level] = loadStructureInfo(path)
    types: dict[str, list[Variant]] = {}
    for name in sorted(grouped):
        levels = tuple(grouped[name][k] for k in sorted(grouped[name]))
        typeName = _VARIANT_NUMBER.sub("", name) or name
        types.setdefault(typeName, []).append(
            Variant(name, dominantWoodNBT(levels[0].struct), levels),
        )
    return {name: BuildingType(name, tuple(variants)) for name, variants in types.items()}


# ---- Grid helpers -------------------------------------------------------------------------

def _windowSums(grid: np.ndarray, width: int, depth: int) -> np.ndarray:
    """Sum of every ``width x depth`` window; result[i, j] covers grid[i:i+width, j:j+depth]."""
    table = np.zeros((grid.shape[0] + 1, grid.shape[1] + 1), dtype=np.float64)
    table[1:, 1:] = grid.cumsum(0).cumsum(1)
    return (
        table[width:, depth:] - table[:-width, depth:]
        - table[width:, :-depth] + table[:-width, :-depth]
    )


def _bandOffset(roadWidth: int) -> int:
    """A centre cell c covers cells ``c - offset .. c - offset + roadWidth - 1`` on each axis."""
    return (roadWidth - 1) // 2


def _stamp(x: int, z: int, roadWidth: int) -> Iterator[tuple[int, int]]:
    """Cells of the ``roadWidth x roadWidth`` square drawn around centre cell ``(x, z)``."""
    h = _bandOffset(roadWidth)
    for ox in range(-h, roadWidth - h):
        for oz in range(-h, roadWidth - h):
            yield x + ox, z + oz


def _dilate(centers: np.ndarray, roadWidth: int) -> np.ndarray:
    """Road band: every centre cell stamped with its square (clipped to the grid)."""
    band = np.zeros(centers.shape, dtype=bool)
    sizeX, sizeZ = centers.shape
    cx, cz = np.nonzero(centers)
    h = _bandOffset(roadWidth)
    for ox in range(-h, roadWidth - h):
        for oz in range(-h, roadWidth - h):
            x, z = cx + ox, cz + oz
            ok = (x >= 0) & (x < sizeX) & (z >= 0) & (z < sizeZ)
            band[x[ok], z[ok]] = True
    return band


def _validCenters(buildings: np.ndarray, roadWidth: int) -> np.ndarray:
    """Cells whose road square stays inside the grid and touches no building."""
    sizeX, sizeZ = buildings.shape
    padded = np.pad(buildings, roadWidth, constant_values=True).astype(np.float64)
    sums = _windowSums(padded, roadWidth, roadWidth)
    first = roadWidth - _bandOffset(roadWidth)
    return sums[first:first + sizeX, first:first + sizeZ] == 0


def _entranceLayout(
    info: StructureInfo, rotation: int, roadWidth: int,
) -> tuple[int, int, str, int, int]:
    """Rotated footprint size and road start relative to the footprint's minimum corner.

    Returns ``(width, depth, direction, startX, startZ)``. The start is the centre cell of the
    first road square: the square lies right in front of the entrance, outside the footprint,
    centred on the door.
    """
    transform = _placementTransform(info.size, ivec3(0, 0, 0), rotation)
    width, depth = (info.size.z, info.size.x) if rotation % 2 else (info.size.x, info.size.z)
    door = transform * info.entrance.pos
    direction = DIRECTIONS[(DIRECTIONS.index(info.entrance.direction) + rotation) % 4]
    h = _bandOffset(roadWidth)
    start = {
        "south": (door.x, depth + h),
        "north": (door.x, h - roadWidth),
        "east": (width + h, door.z),
        "west": (h - roadWidth, door.z),
    }[direction]
    return width, depth, direction, start[0], start[1]


def _toCorners(path: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Keep only the end points and the cells where the road turns."""
    if len(path) <= 2:
        return list(path)
    corners = [path[0]]
    for prev, cell, nxt in zip(path, path[1:], path[2:]):
        if (cell[0] - prev[0], cell[1] - prev[1]) != (nxt[0] - cell[0], nxt[1] - cell[1]):
            corners.append(cell)
    corners.append(path[-1])
    return corners


# ---- Road search --------------------------------------------------------------------------

def _roadCostField(
    blocked: np.ndarray,
    roads: np.ndarray,
    heights: np.ndarray,
    turnCost: float,
    slopeCost: float,
    maxStep: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Multi-source Dijkstra from every road centre cell over (cell, direction) states.

    Returns ``(cost, predecessor)`` with shape ``(sizeX, sizeZ, 4)``. A state's direction is the
    direction of the last step, so changing it costs ``turnCost``: this keeps roads straight.
    maxStep: steps up or down by more than this many blocks are not taken (None = any).
    """
    sizeX, sizeZ = blocked.shape
    cost = np.full((sizeX, sizeZ, 4), np.inf)
    pred = np.full((sizeX, sizeZ, 4), -1, dtype=np.int64)
    heap: list[tuple[float, int, int, int]] = []
    for x, z in zip(*np.nonzero(roads)):
        for d in range(4):
            cost[x, z, d] = 0.0
            heap.append((0.0, int(x), int(z), d))
    heapq.heapify(heap)

    while heap:
        current, x, z, d = heapq.heappop(heap)
        if current > cost[x, z, d]:
            continue
        for nd, (dx, dz) in enumerate(_STEPS):
            nx, nz = x + dx, z + dz
            if not (0 <= nx < sizeX and 0 <= nz < sizeZ) or blocked[nx, nz]:
                continue
            if maxStep is not None and abs(int(heights[nx, nz]) - int(heights[x, z])) > maxStep:
                continue
            step = 1.0 + (turnCost if nd != d else 0.0)
            step += slopeCost * abs(int(heights[nx, nz]) - int(heights[x, z]))
            candidate = current + step
            if candidate < cost[nx, nz, nd]:
                cost[nx, nz, nd] = candidate
                pred[nx, nz, nd] = (x * sizeZ + z) * 4 + d
                heapq.heappush(heap, (candidate, nx, nz, nd))
    return cost, pred


def _tracePath(pred: np.ndarray, x: int, z: int, d: int) -> list[tuple[int, int]]:
    """Follow predecessors from state ``(x, z, d)`` back to a road cell (local coordinates)."""
    sizeZ = pred.shape[1]
    path = [(x, z)]
    state = pred[x, z, d]
    while state >= 0:
        cell, d = divmod(int(state), 4)
        x, z = divmod(cell, sizeZ)
        path.append((x, z))
        state = pred[x, z, d]
    return path


# ---- Planner ------------------------------------------------------------------------------

@dataclass
class _Option:
    """One structure the planner may place, with the cells where it is allowed."""

    variant: int                 # index into BuildingType.variants
    info: StructureInfo
    allowed: np.ndarray | None   # bool grid tested at the footprint centre; None = anywhere


@dataclass
class _Entry:
    """A placed building in local coordinates."""

    typeName: str
    variant: int
    level: int
    info: StructureInfo
    px: int
    pz: int
    rotation: int
    width: int
    depth: int
    direction: str
    start: tuple[int, int]


class _Planner:
    """Incremental placement state on a grid local to the area."""

    def __init__(
        self, heights: np.ndarray, facing: str | None, margin: int, turnCost: float,
        slopeCost: float, flatnessWeight: float, anchorWeight: float, candidatesToVerify: int,
        roadWidth: int,
    ) -> None:
        self.roadWidth = roadWidth
        self.heights = heights
        self.heightsF = heights.astype(np.float64)
        self.facing = facing
        self.margin = margin
        self.turnCost = turnCost
        self.slopeCost = slopeCost
        self.flatnessWeight = flatnessWeight
        self.anchorWeight = anchorWeight
        self.candidatesToVerify = candidatesToVerify
        self.buildings = np.zeros(heights.shape, dtype=bool)  # roads cannot cross these
        self.centers = np.zeros(heights.shape, dtype=bool)    # road centre lines
        self.roads = np.zeros(heights.shape, dtype=bool)      # full road band
        self.entries: list[_Entry] = []
        self.paths: list[list[tuple[int, int]]] = []          # every centre line ever laid
        self._field: tuple[np.ndarray, np.ndarray] | None = None
        self._fieldKey: bytes | None = None

    # -- road cost field, cached while the grids do not change (failed attempts reuse it)
    def _costField(self) -> tuple[np.ndarray, np.ndarray] | None:
        if not self.centers.any():
            return None
        key = self.buildings.tobytes() + self.centers.tobytes()
        if key != self._fieldKey:
            blocked = ~_validCenters(self.buildings, self.roadWidth)
            self._field = _roadCostField(
                blocked, self.centers, self.heights, self.turnCost, self.slopeCost,
            )
            self._fieldKey = key
        return self._field

    def tryPlace(
        self, typeName: str, level: int, options: list[_Option],
        anchor: tuple[float, float] | None = None, anchorWeight: float | None = None,
    ) -> _Entry | None:
        """Place the best of ``options`` at the best free spot; None when nothing fits.

        anchorWeight: pull towards ``anchor`` per cell of distance; None = the planner's
        ``anchorWeight`` (1.0 while there is no road yet).
        """
        if not options:
            return None
        found = self._choose(options, anchor, anchorWeight)
        if found is None:
            return None
        option, px, pz, rotation, width, depth, direction, path = found
        entry = _Entry(
            typeName, option.variant, level, option.info, px, pz, rotation, width, depth,
            direction, path[0],
        )
        self.buildings[px:px + width, pz:pz + depth] = True
        for x, z in path:
            self.centers[x, z] = True
            for cell in _stamp(x, z, self.roadWidth):
                self.roads[cell] = True
        self.entries.append(entry)
        self.paths.append(path)
        return entry

    def tryUpgrade(self, index: int, info: StructureInfo) -> bool:
        """Swap entry ``index`` for ``info`` (its next level) without moving anything else."""
        old = self.entries[index]
        oldSlice = (slice(old.px, old.px + old.width), slice(old.pz, old.pz + old.depth))
        self.buildings[oldSlice] = False
        anchor = (old.px + old.width / 2.0, old.pz + old.depth / 2.0)
        new = self.tryPlace(old.typeName, old.level + 1, [_Option(old.variant, info, None)], anchor)
        if new is None:
            self.buildings[oldSlice] = True
            return False
        self.entries.pop()
        self.entries[index] = new  # keep the original order
        return True

    def _choose(
        self, options: list[_Option], anchor: tuple[float, float] | None,
        anchorWeight: float | None = None,
    ) -> tuple[_Option, int, int, int, int, int, str, list[tuple[int, int]]] | None:
        """Best ``(option, px, pz, rotation, width, depth, direction, road path)``."""
        sizeX, sizeZ = self.buildings.shape
        costField = self._costField()
        occupied = self.buildings | self.roads
        padded = np.pad(occupied, self.margin).astype(np.float64)
        if anchor is None and costField is None:
            anchor = (sizeX / 2.0, sizeZ / 2.0)  # the first building goes to the centre
        candidates: list[tuple[float, int, int, int, int, int, int, str, int, int, int]] = []
        validStart = _validCenters(self.buildings, self.roadWidth)

        for optionIndex, option in enumerate(options):
            info = option.info
            for rotation in range(4):
                width, depth, direction, startX, startZ = _entranceLayout(info, rotation, self.roadWidth)
                if self.facing is not None and direction != self.facing:
                    continue
                if width > sizeX or depth > sizeZ:
                    continue

                # Free footprint + margin (the margin may stick out of the area, the footprint not).
                crowd = _windowSums(padded, width + 2 * self.margin, depth + 2 * self.margin)
                free = crowd[: sizeX - width + 1, : sizeZ - depth + 1] == 0
                count = width * depth
                mean = _windowSums(self.heightsF, width, depth) / count
                meanSq = _windowSums(self.heightsF * self.heightsF, width, depth) / count
                spread = np.sqrt(np.maximum(meanSq - mean * mean, 0.0))

                px, pz = np.nonzero(free)
                sx, sz = px + startX, pz + startZ
                keep = (sx >= 0) & (sx < sizeX) & (sz >= 0) & (sz < sizeZ)
                px, pz, sx, sz = px[keep], pz[keep], sx[keep], sz[keep]
                keep = validStart[sx, sz]
                px, pz, sx, sz = px[keep], pz[keep], sx[keep], sz[keep]
                if option.allowed is not None:  # e.g. only where the biome suits its wood
                    keep = option.allowed[px + width // 2, pz + depth // 2]
                    px, pz, sx, sz = px[keep], pz[keep], sx[keep], sz[keep]

                if costField is None:
                    bestDir = np.zeros(len(px), dtype=np.int64)
                else:
                    bestDir = costField[0][sx, sz].argmin(axis=1)

                score = self.flatnessWeight * spread[px, pz]
                if costField is not None:
                    score = score + costField[0][sx, sz, bestDir]
                if anchor is not None:
                    if anchorWeight is not None:
                        weight = anchorWeight
                    else:
                        weight = 1.0 if costField is None else self.anchorWeight
                    score = score + weight * (
                        np.abs(px + width / 2.0 - anchor[0]) + np.abs(pz + depth / 2.0 - anchor[1])
                    )
                for i in np.nonzero(np.isfinite(score))[0]:
                    candidates.append((
                        float(score[i]), int(px[i]), int(pz[i]), rotation, optionIndex, width,
                        depth, direction, int(sx[i]), int(sz[i]), int(bestDir[i]),
                    ))

        candidates.sort(key=lambda c: c[:5])
        # The cheapest spots often have their road run through their own footprint (the road
        # was searched without it), so after the best few, also try an even sample of the rest.
        head = candidates[:self.candidatesToVerify]
        rest = candidates[self.candidatesToVerify:]
        step = max(1, len(rest) // _EXTRA_CANDIDATES)
        for _, px, pz, rotation, optionIndex, width, depth, direction, sx, sz, d in (
            head + rest[::step]
        ):
            path = [(sx, sz)] if costField is None else _tracePath(costField[1], sx, sz, d)
            band = (cell for x, z in path for cell in _stamp(x, z, self.roadWidth))
            # The road was searched before this footprint existed: it must not run through it.
            if not any(px <= x < px + width and pz <= z < pz + depth for x, z in band):
                return options[optionIndex], px, pz, rotation, width, depth, direction, path
        return None

    def pruneDeadEnds(self) -> None:
        """Remove centre-line branches that lead nowhere (left behind by upgrades)."""
        starts = {e.start for e in self.entries}
        centers = self.centers
        sizeX, sizeZ = centers.shape

        def neighbours(x: int, z: int) -> list[tuple[int, int]]:
            return [
                (x + dx, z + dz) for dx, dz in _STEPS
                if 0 <= x + dx < sizeX and 0 <= z + dz < sizeZ and centers[x + dx, z + dz]
            ]

        queue = deque((int(x), int(z)) for x, z in zip(*np.nonzero(centers)))
        while queue:
            x, z = queue.popleft()
            if not centers[x, z] or (x, z) in starts or len(neighbours(x, z)) > 1:
                continue
            centers[x, z] = False
            queue.extend(neighbours(x, z))
        self.roads = _dilate(centers, self.roadWidth)

    def roadRuns(self) -> Iterator[list[tuple[int, int]]]:
        """Surviving pieces of every laid centre line, each a contiguous run."""
        for path in self.paths:
            run: list[tuple[int, int]] = []
            for cell in path:
                if self.centers[cell]:
                    run.append(cell)
                elif run:
                    yield run
                    run = []
            if run:
                yield run


def planVillage(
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
    facing: str | None = None,
    margin: int | None = None,
    turnCost: float = 4.0,
    slopeCost: float = 2.0,
    flatnessWeight: float = 3.0,
    anchorWeight: float = 0.5,
    requiredSpread: float = 0.6,
    requiredAnchorWeight: float = 2.0,
    candidatesToVerify: int = 30,
    stories: bool = True,
    seed: int | None = None,
    biomes: np.ndarray | None = None,
) -> Blueprint:
    """Plan a village inside ``area`` (see the module docstring for the order).

    heightmap:    ``HEIGHTMAP_TYPE`` heights for ``area``, indexed ``[x - offset.x, z - offset.y]``.
    required:     functional types that must appear at least once (placed first, in order).
    fill:         types repeated until the area is full; None = every type in ``catalog``.
    upgrade:      use the space left over to upgrade buildings to their next level.
    upgradeShare: at most this share of each type's buildings is above level 1 (at least one
                  building may always be), so houses mix levels instead of all looking the
                  same. While filling, every other building of a type with a level 2 is tried
                  at level 2 first (with 0.5). 1.0 = no limit.
    maxBuildings: stop filling at this many buildings (None = as many as fit).
    roadWidth:    road width in cells. The road is planned as a centre line whose
                  ``roadWidth x roadWidth`` square must fit everywhere without touching a
                  building; even widths extend one cell more to the east / south.
    requiredSpread: required buildings aim at points spread evenly on an ellipse around the
                  area centre; this is its radius as a share of half the area size
                  (0 = all aim at the centre, 1 = at the edge).
    requiredAnchorWeight: how strongly they are pulled to those points, per cell of distance
                  (above 1 beats the cost of a longer road).
    facing:       force every entrance to face this direction; None tries all four.
    margin:       free cells kept around each structure; None = ``roadWidth``, so a road always
                  fits between two buildings and the network cannot get walled in.
    stories:      give each building a story book from its folder's ``story.md`` (see story/).
    seed:         random seed for stories, names and chests (None = different every run).
    biomes:       biome id per cell, same shape as ``heightmap``; picks material variants by
                  biome and is stored on each placement for wood swapping. None = ignore.
    """
    heights = np.asarray(heightmap)
    if heights.shape != (area.size.x, area.size.y):
        msg = f"heightmap shape {heights.shape} does not match area size {tuple(area.size)}"
        raise ValueError(msg)
    if facing is not None and facing not in DIRECTIONS:
        msg = f"Unknown facing {facing!r}; expected one of {DIRECTIONS}"
        raise ValueError(msg)
    if roadWidth < 1:
        msg = "roadWidth must be >= 1"
        raise ValueError(msg)
    if margin is None:
        margin = roadWidth
    if margin < 0:
        msg = "margin must be >= 0"
        raise ValueError(msg)
    if not 0.0 <= upgradeShare <= 1.0:
        msg = "upgradeShare must be between 0 and 1"
        raise ValueError(msg)
    if not 0.0 <= requiredSpread <= 1.0:
        msg = "requiredSpread must be between 0 and 1"
        raise ValueError(msg)
    fillTypes = list(catalog) if fill is None else list(fill)
    for name in [*required, *fillTypes]:
        if name not in catalog:
            msg = f"Unknown building type {name!r}; catalog has {sorted(catalog)}"
            raise ValueError(msg)

    if biomes is not None and np.shape(biomes) != heights.shape:
        msg = f"biomes shape {np.shape(biomes)} does not match heightmap shape {heights.shape}"
        raise ValueError(msg)
    biomeWood = (
        None if biomes is None
        else np.vectorize(lambda b: woodForBiome(b, default="oak"), otypes=[object])(biomes)
    )

    def options(name: str, level: int = 0) -> list[_Option]:
        """Level ``level`` of every variant, each limited to the biomes that suit its wood."""
        variants = catalog[name].variants
        if biomeWood is None or len(variants) == 1:
            return [
                _Option(i, v.levels[level], None)
                for i, v in enumerate(variants) if level < len(v.levels)
            ]
        # A biome that suits any variant's wood only takes those variants, at every level.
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

    planner = _Planner(
        heights, facing, margin, turnCost, slopeCost, flatnessWeight, anchorWeight,
        candidatesToVerify, roadWidth,
    )

    # 1. Functional buildings: one of each, spread around the centre instead of bunched up.
    sizeX, sizeZ = heights.shape
    start = np.random.default_rng(seed).uniform(0.0, 2.0 * np.pi)
    missing = []
    for i, name in enumerate(required):
        angle = start + 2.0 * np.pi * i / len(required)
        anchor = (
            sizeX / 2.0 * (1.0 + requiredSpread * np.cos(angle)),
            sizeZ / 2.0 * (1.0 + requiredSpread * np.sin(angle)),
        )
        if planner.tryPlace(name, 0, options(name), anchor, requiredAnchorWeight) is None:
            missing.append(name)
    if missing:
        msg = f"Area {area} is too small for the required buildings: {missing}"
        raise ValueError(msg)

    def counts(name: str) -> tuple[int, int]:
        """(buildings, buildings above level 1) of type ``name`` so far."""
        own = [e for e in planner.entries if e.typeName == name]
        return len(own), sum(e.level > 0 for e in own)

    def mayUpgradeOneMore(name: str) -> bool:
        total, upgraded = counts(name)
        return upgraded + 1 <= max(1, int(upgradeShare * total))

    # 2. Fill: types take turns until none fits. Every other one (upgradeShare) tries level 2
    #    first, falling back to level 1, so the village does not look all the same.
    active = list(fillTypes)
    while active and (maxBuildings is None or len(planner.entries) < maxBuildings):
        for name in list(active):
            if maxBuildings is not None and len(planner.entries) >= maxBuildings:
                break
            total, upgraded = counts(name)
            if (
                upgrade and maxLevels(name) > 1
                and upgraded + 1 <= upgradeShare * (total + 1)
                and planner.tryPlace(name, 1, options(name, 1)) is not None
            ):
                continue
            if planner.tryPlace(name, 0, options(name)) is None:
                active.remove(name)

    # 3. Upgrades with the leftover space; never moves or removes another building.
    changed = upgrade
    while changed:
        changed = False
        for index, entry in enumerate(planner.entries):
            levels = catalog[entry.typeName].variants[entry.variant].levels
            if entry.level + 1 >= len(levels):
                continue
            if entry.level == 0 and not mayUpgradeOneMore(entry.typeName):
                continue
            if planner.tryUpgrade(index, levels[entry.level + 1]):
                changed = True
    planner.pruneDeadEnds()

    offset = area.offset
    blueprint = Blueprint(area, heights, roadWidth)
    for e in planner.entries:
        footprint = (slice(e.px, e.px + e.width), slice(e.pz, e.pz + e.depth))
        centre = (e.px + e.width // 2, e.pz + e.depth // 2)
        variants = catalog[e.typeName].variants
        blueprint.placements.append(Placement(
            typeName=e.typeName,
            variant=variants[e.variant].name,
            level=e.level,
            info=e.info,
            # The structure's own ground layers replace the terrain surface; a structure
            # that starts with a floor stands on top of the terrain.
            position=ivec3(
                offset.x + e.px,
                int(np.median(heights[footprint])) - e.info.groundLayers,
                offset.y + e.pz,
            ),
            rotation=e.rotation,
            footprint=Rect(ivec2(offset.x + e.px, offset.y + e.pz), ivec2(e.width, e.depth)),
            entranceDirection=e.direction,
            roadStart=ivec2(offset.x + e.start[0], offset.y + e.start[1]),
            biome=None if biomes is None else str(biomes[centre]),
            keepWood=len(variants) > 1,
            book=teller.bookFor(e.info.path, e.info.struct, doorChestSpot(e.info)) if teller is not None else None,
        ))
    for run in planner.roadRuns():
        blueprint.roads.append(Road(tuple(
            ivec2(offset.x + x, offset.y + z) for x, z in _toCorners(run)
        )))
    return blueprint


def planVillageInWorld(
    editor: Editor,
    paths: Sequence[str | Path],
    area: Rect | None = None,
    **kwargs,
) -> Blueprint:
    """Load the structures and the terrain, then ``planVillage``.

    area: XZ rectangle to stay in; None uses the in-game build area (``/buildarea``).
    """
    if area is None:
        area = editor.getBuildArea().toRect()
    catalog = loadCatalog(paths)
    worldSlice = editor.loadWorldSlice(area)
    heightmap = worldSlice.heightmaps[HEIGHTMAP_TYPE]
    return planVillage(
        catalog, area, heightmap, biomes=_surfaceBiomes(worldSlice, area, heightmap), **kwargs,
    )


def _surfaceBiomes(worldSlice, area: Rect, heightmap: np.ndarray) -> np.ndarray:
    """Biome id of the ground surface for every cell of ``area``.

    Minecraft stores biomes per 4x4x4 cell, so one lookup per 4x4 column block is enough.
    """
    biomes = np.empty(heightmap.shape, dtype=object)
    for x in range(0, heightmap.shape[0], 4):
        for z in range(0, heightmap.shape[1], 4):
            y = int(heightmap[x, z]) - 1  # the ground block, not the air above it
            biomes[x:x + 4, z:z + 4] = worldSlice.getBiomeGlobal(
                ivec3(area.offset.x + x, y, area.offset.y + z),
            )
    return biomes


# ---- Building -----------------------------------------------------------------------------

# Small plants standing where the path to a door goes; they are cleared with it.
_PLANTS = frozenset(f"minecraft:{name}" for name in (
    "short_grass", "tall_grass", "fern", "large_fern", "dead_bush", "bush",
    "dandelion", "poppy", "blue_orchid", "allium", "azure_bluet", "oxeye_daisy",
    "cornflower", "lily_of_the_valley", "red_tulip", "orange_tulip", "white_tulip",
    "pink_tulip",
))


_MAX_ENTRANCE_WIDTH = 4  # widest door row / fence opening the path is widened to


def _entranceCells(info: StructureInfo, grid: dict[tuple[int, int, int], str]) -> list[tuple[int, int]]:
    """Relative ``(x, z)`` of every cell of the entrance: both halves of a double door, or
    the whole width of a fence opening."""
    entrance = info.entrance
    dx, dz = _DIRECTION_VECTORS[entrance.direction]
    sideX, sideZ = -dz, dx  # along the wall

    def isEntrance(x: int, z: int) -> bool:
        name = grid.get((x, entrance.pos.y, z), STRUCTURE_VOID)
        if entrance.source == "door":
            return name.endswith("_door")
        return name.endswith("_fence_gate") or name in AIR_BLOCKS or name in _PLANTS

    cells = [(entrance.pos.x, entrance.pos.z)]
    for sign in (1, -1):
        x, z = entrance.pos.x, entrance.pos.z
        while len(cells) < _MAX_ENTRANCE_WIDTH:
            x, z = x + sign * sideX, z + sign * sideZ
            if not isEntrance(x, z):
                break
            cells.append((x, z))
    return cells


_DIRECTION_NAMES = {v: k for k, v in _DIRECTION_VECTORS.items()}
_FLOOR_SKIP = re.compile(r"_door$|_trapdoor$|water|lava|_carpet$|_pressure_plate$")
_doorChestCache: dict[Path, tuple[ivec3, str] | None] = {}


def doorChestSpot(info: StructureInfo) -> tuple[ivec3, str] | None:
    """Where a new chest for the building's book goes: right inside the entrance, beside the
    way in so it never blocks it, on a floor with headroom to open. Returns the relative cell
    and the chest's facing (its front towards the way in), or None when there is no room.

    Tried in order: one cell in from the door on either side, then two cells in. The lane
    walked from every cell of the entrance (both halves of a double door) is kept clear, and
    the chest stands on the floor of the way in at that depth (one step up from the door's
    level counts, e.g. a raised floor just inside).
    """
    if info.path in _doorChestCache:
        return _doorChestCache[info.path]
    grid = {(p.x, p.y, p.z): b.id for p, b in iterBlocksNBT(info.struct)}
    entrance = info.entrance
    dx, dz = _DIRECTION_VECTORS[entrance.direction]  # outwards
    sideX, sideZ = -dz, dx
    y = entrance.pos.y
    cells = _entranceCells(info, grid)
    lane = {(x - n * dx, z - n * dz) for x, z in cells for n in range(0, 4)}

    def open_(x: int, y_: int, z: int) -> bool:
        """Air, or something thin a player walks through (carpet, pressure plate, plants)."""
        name = grid.get((x, y_, z), STRUCTURE_VOID)
        return name in AIR_BLOCKS or name in _PLANTS or name.endswith(("_carpet", "_pressure_plate"))

    def walkLevel(x: int, z: int, level: int) -> int | None:
        """Feet level of a walkable cell at (x, z): ``level`` or one step up; None = blocked."""
        for yy in (level, level + 1):
            if open_(x, yy, z) and open_(x, yy + 1, z):
                below = grid.get((x, yy - 1, z), STRUCTURE_VOID)
                if below not in _EMPTY:
                    return yy
        return None

    spot = None
    level = y
    for depth in (1, 2):
        # The floor of the way in at this depth: the chest stands on the same floor.
        inner = walkLevel(entrance.pos.x - depth * dx, entrance.pos.z - depth * dz, level)
        if inner is None:
            break  # the way in is blocked here: nothing deeper is reachable
        level = y = inner
        for sign in (1, -1):
            for ex, ez in cells:
                x, z = ex + sign * sideX - depth * dx, ez + sign * sideZ - depth * dz
                if (x, z) in lane or not (0 <= x < info.size.x and 0 <= z < info.size.z):
                    continue
                below = grid.get((x, y - 1, z), STRUCTURE_VOID)
                if not open_(x, y, z) or grid.get((x, y + 1, z), STRUCTURE_VOID) not in AIR_BLOCKS:
                    continue
                if below in _EMPTY or _FLOOR_SKIP.search(below):
                    continue
                spot = (ivec3(x, y, z), _DIRECTION_NAMES[(-sign * sideX, -sign * sideZ)])
                break
            if spot is not None:
                break
        if spot is not None:
            break
    _doorChestCache[info.path] = spot
    return spot


def _doorPathCells(placement: Placement) -> list[ivec3]:
    """World positions to turn into path between the entrance and the footprint edge.

    Walks outwards inside the structure from every cell of the entrance (a double door gets
    a path two cells wide), on the layer right under the door, wherever walking level above
    it is open:
    * in the structure's own ground layers (``groundLayersNBT``: grass, dirt, paving and the
      steps set into it) every block becomes path, except liquids;
    * on a floor layer (e.g. a house standing on planks) only empty cells get path, on the
      terrain under them; the structure's own steps and porch are kept.
    """
    info = placement.info
    grid = {(p.x, p.y, p.z): b.id for p, b in iterBlocksNBT(info.struct)}
    transform = _placementTransform(info.size, placement.position, placement.rotation)
    dx, dz = _DIRECTION_VECTORS[info.entrance.direction]
    cells = []
    for x, z in _entranceCells(info, grid):
        cells += _pathFrom(x, z, dx, dz, info, grid, transform)
    return cells


_EMPTY = AIR_BLOCKS | {STRUCTURE_VOID}
_LIQUIDS = frozenset({"minecraft:water", "minecraft:lava"})


def _pathFrom(
    x: int, z: int, dx: int, dz: int, info: StructureInfo,
    grid: dict[tuple[int, int, int], str], transform: Transform,
) -> list[ivec3]:
    """Path cells from relative ``(x, z)`` outwards to the footprint edge (see _doorPathCells)."""
    surfaceY = info.entrance.pos.y - 1  # the layer the door stands on
    inGround = surfaceY < info.groundLayers
    cells = []
    while 0 <= x < info.size.x and 0 <= z < info.size.z:
        name = grid.get((x, surfaceY, z), STRUCTURE_VOID)
        above = grid.get((x, surfaceY + 1, z), STRUCTURE_VOID)
        if above in _EMPTY or above in _PLANTS:
            if name in _EMPTY:
                # Open down to the terrain: put the path on the terrain surface itself.
                if all(grid.get((x, y, z), STRUCTURE_VOID) in _EMPTY for y in range(surfaceY)):
                    cells.append(transform * ivec3(x, -1, z))
            elif inGround and name not in _LIQUIDS:
                cells.append(transform * ivec3(x, surfaceY, z))
        x, z = x + dx, z + dz
    return cells


def buildBlueprint(
    editor: Editor,
    blueprint: Blueprint,
    roadBlock: Block | str = "minecraft:dirt_path",
    swapWood: bool = True,
    **buildKwargs,
) -> None:
    """Build every placement, then lay the roads on the ground surface. Inside each
    structure the road is carried on to the door over its own ground (``_doorPathCells``).

    swapWood:    swap wood to the placement's biome wood, except for variants chosen by
                 biome (``Placement.keepWood``), which keep their own material.
    buildKwargs: passed to ``buildFromNBT`` (foundation, keep, ...). The biome comes from the
                 blueprint, so ``biome`` is not accepted here.
    """
    if "biome" in buildKwargs:
        msg = "biome comes from the blueprint; use swapWood=False to keep the original wood"
        raise TypeError(msg)
    if isinstance(roadBlock, str):
        roadBlock = Block(roadBlock)
    for placement in blueprint.placements:
        book = placement.book
        biome = placement.biome if swapWood and not placement.keepWood else None
        buildFromNBT(
            editor, placement.info.struct, placement.position, placement.rotation,
            biome=biome,
            maxLayer=placement.unfinishedLayer if placement.unfinished else None, **buildKwargs,
        )
        # Carry the road on to the door across the structure's own yard.
        with placementSettings(editor):
            for cell in _doorPathCells(placement):
                editor.placeBlockGlobal(cell, roadBlock)
                editor.placeBlockGlobal(cell + ivec3(0, 1, 0), Block("minecraft:air"))
            # The book, in a new chest just inside the door (see doorChestSpot).
            if book is not None:
                transform = _placementTransform(placement.info.size, placement.position, placement.rotation)
                at = transform * book.chestPos
                fx, fz = _DIRECTION_VECTORS[book.chestFacing]
                ahead = transform * (book.chestPos + ivec3(fx, 0, fz)) - at
                editor.placeBlockGlobal(at, Block(
                    "minecraft:chest",
                    {"facing": _DIRECTION_NAMES[(ahead.x, ahead.z)], "type": "single"},
                    data=f"{{Items:[{{Slot:13b,{book.itemSNBT()[1:]}]}}",
                ))

    offset = blueprint.area.offset
    air = Block("minecraft:air")
    with placementSettings(editor):
        for x, z in blueprint.roadCells():
            groundY = int(blueprint.heightmap[x - offset.x, z - offset.y])
            editor.placeBlockGlobal(ivec3(x, groundY - 1, z), roadBlock)
            # Clear grass / flowers standing on the road.
            editor.placeBlockGlobal(ivec3(x, groundY, z), air)
            editor.placeBlockGlobal(ivec3(x, groundY + 1, z), air)


def renderAscii(blueprint: Blueprint) -> str:
    """Top view for debugging: letters = structures, '+' = road, '*' = centre of the first
    road square in front of each entrance, ',' / '#' = farm / wall belt (north up)."""
    area = blueprint.area
    canvas = [["." for _ in range(area.size.x)] for _ in range(area.size.y)]
    # Reserved belts (planTown): ',' = farm belt, '#' = wall belt.
    for zone, mark in ((blueprint.wallZone, "#"), (blueprint.farmZone, ","), (blueprint.townBounds, ".")):
        if zone is None:
            continue
        for z in range(max(zone.offset.y, area.offset.y), min(zone.offset.y + zone.size.y, area.offset.y + area.size.y)):
            for x in range(max(zone.offset.x, area.offset.x), min(zone.offset.x + zone.size.x, area.offset.x + area.size.x)):
                canvas[z - area.offset.y][x - area.offset.x] = mark
    for x, z in blueprint.roadCells():
        canvas[z - area.offset.y][x - area.offset.x] = "+"
    legend = []
    for i, placement in enumerate(blueprint.placements):
        letter = (string := "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz")[i % len(string)]
        fp = placement.footprint
        for x in range(fp.offset.x, fp.offset.x + fp.size.x):
            for z in range(fp.offset.y, fp.offset.y + fp.size.y):
                canvas[z - area.offset.y][x - area.offset.x] = letter
        start = placement.roadStart
        canvas[start.y - area.offset.y][start.x - area.offset.x] = "*"
        legend.append(
            f"{letter}: {placement.info.path.name} ({placement.typeName} / {placement.variant} "
            f"level {placement.level + 1}, biome {placement.biome}) "
            f"at {tuple(placement.position)} rotation {placement.rotation}, "
            f"entrance {placement.entranceDirection}"
            + (f", book {placement.book.title!r}" if placement.book is not None else "")
        )
    legend.append(f"road cells: {blueprint.roadCellCount}")
    return "\n".join(["".join(row) for row in canvas] + legend)


# ---- Test ---------------------------------------------------------------------------------

if __name__ == "__main__":
    # Usage (from the project folder, with Minecraft + GDMC-HTTP running):
    #   1. in game: /buildarea set <x1> <y1> <z1> <x2> <y2> <z2>
    #   2. venv/bin/python -m blueprint.blueprint          (town: plaza + streets, see town.py)
    #      venv/bin/python -m blueprint.blueprint --old    (the earlier planVillage, to compare)
    # The village is planned inside the build area and built straight away.
    import sys
    import time

    from blueprint.town import buildTown

    logging.basicConfig(level=logging.INFO)
    # shop_2 is left out: it has no door or fence opening, so it cannot get a road.
    structurePaths = [
        "building/church/church_1.nbt",
        "building/bakery/bakery_2.nbt",
        "building/smith/smith_1.nbt",
        "building/smith/smith_2.nbt",
        "building/lumber/lumber_1.nbt",
        "building/chalet1/chalet_1.nbt",
        "building/chalet2/chalet_2.nbt",
    ]
    began = time.perf_counter()
    editor = Editor(buffering=True)
    editor.checkConnection()
    if "--old" in sys.argv[1:]:
        plan = planVillageInWorld(
            editor, structurePaths,
            required=["church", "bakery", "smith", "lumber"],  # functional: one of each
            fill=["chalet"],                                    # houses fill the rest
        )
        print(renderAscii(plan))
        buildBlueprint(editor, plan)
        editor.flushBuffer()
        extras = None
    else:
        plan, extras = buildTown(
            editor, structurePaths,
            required=["church", "bakery", "smith", "lumber"],  # functional: one of each
            fill=["chalet"],                                    # houses fill the rest
        )
        print(renderAscii(plan))
    done = time.perf_counter()
    print(
        f"Done: {len(plan.placements)} buildings, {plan.roadCellCount} road cells"
        + (f", {len(extras.lamps)} lanterns, {sum(f.animal is None for f in extras.fields)} fields, "
           f"{sum(f.animal is not None for f in extras.fields)} pastures, {len(extras.signs)} signs, chronicle "
           f"{extras.chronicle.title!r}" if extras is not None else "")
        + f" in {done - began:.0f}s"
    )
