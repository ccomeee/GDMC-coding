"""Reading the real ground under trees, and clearing trees out of the way.

The heightmap ``MOTION_BLOCKING_NO_LEAVES`` stops at tree trunks (logs block motion), so on
a forested map it reports the top of every trunk as "ground". ``groundHeights`` walks down
through tree blocks to the soil, and ``clearTrees`` removes whole trees (trunk, branches and
the leaves around them) where buildings and roads will go, so nothing floats or is cut in
half.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable

import numpy as np
from gdpc import Block, Editor
from gdpc.vector_tools import Rect, ivec3

from nbt_builder import placementSettings

__all__ = ["clearTrees", "groundHeights", "hollowGround", "isTreeBlock"]

_TREE_SUFFIXES = ("_log", "_wood", "_leaves", "_stem", "_hyphae", "_mushroom_block")
_TREE_EXTRA = frozenset({
    "minecraft:mangrove_roots", "minecraft:muddy_mangrove_roots", "minecraft:vine",
    "minecraft:bee_nest", "minecraft:cocoa", "minecraft:moss_carpet", "minecraft:pale_moss_carpet",
    "minecraft:pale_hanging_moss", "minecraft:mushroom_stem", "minecraft:shroomlight",
    "minecraft:nether_wart_block", "minecraft:warped_wart_block",
})
_WOOD_SUFFIXES = ("_log", "_wood", "_stem", "_hyphae", "_mushroom_block")
_FLUIDS = frozenset({"minecraft:water", "minecraft:lava", "minecraft:bubble_column"})
_LEAF_REACH = 6     # leaves never stand more than 6 blocks from their tree's wood
_TREE_REACH = 12    # horizontal limit of one tree around the column it was found in
_MIN_CROWN = 4      # a trunk left with fewer leaves than this is removed as well
_TRIM_SHARE = 0.15  # a crown with more than this share in the way goes as a whole tree
_AIR = Block("minecraft:air")


# Things that float on water: the heightmap stops on them, but the cell is water.
_FLOATING = frozenset({"minecraft:lily_pad"})
_OPEN = frozenset({
    "minecraft:air", "minecraft:cave_air", "minecraft:void_air", "minecraft:short_grass",
    "minecraft:tall_grass", "minecraft:fern", "minecraft:large_fern", "minecraft:dead_bush",
    "minecraft:bush", "minecraft:firefly_bush", "minecraft:leaf_litter", "minecraft:pink_petals",
    "minecraft:wildflowers", "minecraft:sweet_berry_bush", "minecraft:lily_pad",
})
_OPEN_SUFFIXES = ("_sapling", "_tulip", "_flower", "_orchid", "_petals")
_OPEN_FLOWERS = frozenset({
    "minecraft:dandelion", "minecraft:poppy", "minecraft:allium", "minecraft:azure_bluet",
    "minecraft:oxeye_daisy", "minecraft:cornflower", "minecraft:lily_of_the_valley",
    "minecraft:sunflower", "minecraft:lilac", "minecraft:rose_bush", "minecraft:peony",
})


def _isOpen(blockId: str) -> bool:
    """Air or a plant: nothing a road or a house could stand on."""
    return blockId in _OPEN or blockId in _OPEN_FLOWERS or blockId.endswith(_OPEN_SUFFIXES)


def isTreeBlock(blockId: str) -> bool:
    """Wood, leaves and the small things that grow on trees (vines, nests, ...)."""
    return blockId.endswith(_TREE_SUFFIXES) or blockId in _TREE_EXTRA


def _isWood(blockId: str) -> bool:
    return blockId.endswith(_WOOD_SUFFIXES) or blockId == "minecraft:mangrove_roots"


def groundHeights(worldSlice, rect: Rect, heightmap: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(ground, water)`` for every cell of ``rect``.

    ground: first free y above the soil, i.e. ``heightmap`` with trees walked down: through
            trunks, and through branches and the air and plants under them.
    water:  True where the surface block is a fluid (water, lava), also under a lily pad.
    """
    ground = np.array(heightmap, dtype=np.int64)
    water = np.zeros(ground.shape, dtype=bool)
    ox, oz = rect.offset.x, rect.offset.y
    bottom = worldSlice.yBegin
    for x in range(ground.shape[0]):
        for z in range(ground.shape[1]):
            y = int(ground[x, z])
            blockId = worldSlice.getBlockGlobal(ivec3(ox + x, y - 1, oz + z)).id
            # Under a tree (or a lily pad) keep going: through the wood and leaves, and through
            # the air and plants under a branch, down to the soil or the water.
            if isTreeBlock(blockId) or blockId in _FLOATING:
                while y - 1 > bottom and (isTreeBlock(blockId) or _isOpen(blockId)):
                    y -= 1
                    blockId = worldSlice.getBlockGlobal(ivec3(ox + x, y - 1, oz + z)).id
            ground[x, z] = y
            water[x, z] = blockId in _FLUIDS
    return ground, water


def hollowGround(worldSlice, rect: Rect, ground: np.ndarray, depth: int = 2) -> np.ndarray:
    """True where the surface is only a thin crust over a hole: one of the ``depth`` blocks
    right under the surface block is air or fluid (the roof of a cave, an overhang, a thin
    rim over water). A road, wall or
    house there would look like it floats once the crust is seen from the side.
    """
    hollow = np.zeros(ground.shape, dtype=bool)
    ox, oz = rect.offset.x, rect.offset.y
    holes = ("minecraft:air", "minecraft:cave_air", "minecraft:water", "minecraft:lava")
    for x in range(ground.shape[0]):
        for z in range(ground.shape[1]):
            g = int(ground[x, z])
            for k in range(2, depth + 2):
                if worldSlice.getBlockGlobal(ivec3(ox + x, g - k, oz + z)).id in holes:
                    hollow[x, z] = True
                    break
    return hollow


def clearTrees(
    editor: Editor,
    worldSlice,
    rect: Rect,
    ground: np.ndarray,
    columns: Iterable[tuple[int, int]],
    headroom: int = 4,
    trim: bool = True,
) -> int:
    """Remove every tree that reaches into ``columns`` (world XZ); returns blocks removed.

    trim: False = a tree that hangs any leaf into the columns goes whole (for buildings and the
    wall, so no crown is left pressed against a wall).

    A column counts as reached when a tree block stands in it between the ground and
    ``headroom`` blocks above it (wood at any height). The tree's wood is followed through
    touching wood blocks, and leaves within 6 blocks of that wood go with it, so no floating
    canopies or half trunks are left behind. A leaf whose own ``distance`` says another log is
    nearer stays, so a neighbouring tree is not stripped bare. A tree that only hangs a few
    leaves into the columns (at most ``_TRIM_SHARE`` of its crown) is trimmed instead; more,
    and it goes whole rather than standing with its crown sliced flat. A trunk left with fewer
    than ``_MIN_CROWN`` leaves goes too. ``rect``/``ground`` describe ``worldSlice``'s area
    (``ground`` from ``groundHeights``); trees are only followed inside it.
    """
    ox, oz = rect.offset.x, rect.offset.y
    sizeX, sizeZ = ground.shape
    top = worldSlice.yEnd
    surface = worldSlice.heightmaps["WORLD_SURFACE"]  # above this column's highest block: air

    def inside(x: int, z: int) -> bool:
        return 0 <= x - ox < sizeX and 0 <= z - oz < sizeZ

    def blockAt(p: ivec3) -> str:
        return worldSlice.getBlockGlobal(p).id

    removed: set[tuple[int, int, int]] = set()
    seeds: list[ivec3] = []
    cutColumns = list(columns)
    for x, z in cutColumns:
        if not inside(x, z):
            continue
        g = int(ground[x - ox, z - oz])
        for y in range(g, int(surface[x - ox, z - oz])):
            blockId = blockAt(ivec3(x, y, z))
            if _isWood(blockId) or (y < g + headroom and isTreeBlock(blockId)):
                seeds.append(ivec3(x, y, z))

    def takeTree(seed: ivec3) -> list[ivec3]:
        """The blocks of the tree ``seed`` belongs to (only ``seed`` if it is a lone leaf)."""
        # 1. The wood of this tree: connected wood blocks (diagonals too, for branches).
        wood = []
        queue = deque([seed])
        seen = {(seed.x, seed.y, seed.z)}
        while queue:
            p = queue.popleft()
            blockId = blockAt(p)
            if not isTreeBlock(blockId):
                continue
            if p != seed and not _isWood(blockId):
                continue
            wood.append(p)
            if not _isWood(blockId):
                continue  # a seed that is only a leaf or vine: remove just that
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dz in (-1, 0, 1):
                        q = ivec3(p.x + dx, p.y + dy, p.z + dz)
                        key = (q.x, q.y, q.z)
                        if (
                            key in seen or not inside(q.x, q.z) or q.y >= top
                            or q.y < ground[q.x - ox, q.z - oz]
                            or abs(q.x - seed.x) > _TREE_REACH or abs(q.z - seed.z) > _TREE_REACH
                        ):
                            continue
                        seen.add(key)
                        queue.append(q)
        # 2. Its leaves (and vines, nests, ...): within reach of that wood.
        tree = list(wood)
        if any(_isWood(blockAt(p)) for p in wood):
            frontier = deque((p, 0) for p in wood)
            near = {(p.x, p.y, p.z) for p in wood}
            while frontier:
                p, distance = frontier.popleft()
                if distance >= _LEAF_REACH:
                    continue
                for dx, dy, dz in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
                    q = ivec3(p.x + dx, p.y + dy, p.z + dz)
                    key = (q.x, q.y, q.z)
                    if key in near or not inside(q.x, q.z) or q.y >= top:
                        continue
                    block = worldSlice.getBlockGlobal(q)
                    if not isTreeBlock(block.id) or _isWood(block.id):
                        continue
                    # A leaf knows how far its nearest log is. Nearer than this tree's wood: it
                    # belongs to a neighbouring tree, which keeps its crown.
                    nearest = block.states.get("distance")
                    if nearest is not None and int(nearest) < distance + 1:
                        continue
                    near.add(key)
                    tree.append(q)
                    frontier.append((q, distance + 1))
        return tree

    cut = set(cutColumns)

    def inCut(p: ivec3) -> bool:
        return (p.x, p.z) in cut and p.y < ground[p.x - ox, p.z - oz] + headroom

    def ownerLog(leaf: ivec3) -> ivec3 | None:
        """The log a leaf hangs from: follow its ``distance`` down to 1, then the wood beside."""
        here = leaf
        for _ in range(_LEAF_REACH + 1):
            best, bestDistance = None, int(worldSlice.getBlockGlobal(here).states.get("distance", 7))
            for dx, dy, dz in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
                q = ivec3(here.x + dx, here.y + dy, here.z + dz)
                if not inside(q.x, q.z) or q.y >= top:
                    continue
                block = worldSlice.getBlockGlobal(q)
                if _isWood(block.id):
                    return q
                distance = block.states.get("distance")
                if isTreeBlock(block.id) and distance is not None and int(distance) < bestDistance:
                    best, bestDistance = q, int(distance)
            if best is None:
                return None
            here = best
        return None

    trimmed: set[tuple[int, int, int]] = set()  # logs whose trees were looked at already
    for seed in seeds:
        if (seed.x, seed.y, seed.z) in removed:
            continue
        if _isWood(blockAt(seed)):
            removed.update((p.x, p.y, p.z) for p in takeTree(seed))
            continue
        # A leaf: whole tree, unless only a little of its crown is in the way (then trimmed).
        log = ownerLog(seed)
        if log is None:
            removed.add((seed.x, seed.y, seed.z))
            continue
        if (log.x, log.y, log.z) in trimmed:
            removed.add((seed.x, seed.y, seed.z))
            continue
        tree = takeTree(log)
        leaves = [p for p in tree if not _isWood(blockAt(p))]
        inTheWay = [p for p in leaves if inCut(p)]
        if not trim or len(inTheWay) > _TRIM_SHARE * len(leaves):
            # Cutting this much would leave a crown sliced flat: the whole tree goes.
            removed.update((p.x, p.y, p.z) for p in tree)
        else:
            removed.update((p.x, p.y, p.z) for p in inTheWay)
            removed.add((seed.x, seed.y, seed.z))
            trimmed.update((p.x, p.y, p.z) for p in tree if _isWood(blockAt(p)))

    # 3. Trunks left bare: a tree whose crown was cut away (it hung over a house or a street)
    # would stand as a leafless pole. One with fewer than _MIN_CROWN leaves goes too.
    trunks: set[tuple[int, int, int]] = set()
    for x, y, z in list(removed):
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    q = (x + dx, y + dy, z + dz)
                    if q not in removed and q not in trunks and inside(q[0], q[2]) and q[1] < top \
                            and _isWood(blockAt(ivec3(*q))):
                        trunks.add(q)
    checked: set[tuple[int, int, int]] = set()
    for q in trunks:
        if q in checked:
            continue
        tree = [p for p in takeTree(ivec3(*q)) if (p.x, p.y, p.z) not in removed]
        checked.update((p.x, p.y, p.z) for p in tree)
        leaves = [p for p in tree if not _isWood(blockAt(p))]
        if len(leaves) < _MIN_CROWN:
            removed.update((p.x, p.y, p.z) for p in tree)
    with placementSettings(editor):  # one batch: entering and leaving it waits for the server
        for x, y, z in removed:
            editor.placeBlockGlobal(ivec3(x, y, z), _AIR)
    return len(removed)
