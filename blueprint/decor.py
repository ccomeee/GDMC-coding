"""Small touches that make a generated town look lived in rather than pasted.

* ``weatherer``: a replacer that ages stone (some bricks mossy or cracked, some cobblestone
  mossy), so copies of one building are not identical block for block.
* Gardens: flowers, grass and the odd bush on the unused grass between houses.
* An unfinished house at the edge of town, with scaffolding, so the town is still growing.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, replace

import numpy as np
from gdpc import Block, Editor
from gdpc.vector_tools import ivec3

from nbt_builder import placementSettings

from .blueprint import Blueprint

__all__ = ["Garden", "buildGardens", "buildScaffolding", "markUnfinished", "planGardens", "weatherer"]

# block id -> (share replaced, replacements); stairs, slabs and walls keep their states.
_WEATHER = {
    "minecraft:stone_bricks": (0.16, ("minecraft:mossy_stone_bricks", "minecraft:cracked_stone_bricks")),
    "minecraft:stone_brick_stairs": (0.12, ("minecraft:mossy_stone_brick_stairs",)),
    "minecraft:stone_brick_slab": (0.12, ("minecraft:mossy_stone_brick_slab",)),
    "minecraft:stone_brick_wall": (0.12, ("minecraft:mossy_stone_brick_wall",)),
    "minecraft:cobblestone": (0.15, ("minecraft:mossy_cobblestone",)),
    "minecraft:cobblestone_stairs": (0.12, ("minecraft:mossy_cobblestone_stairs",)),
    "minecraft:cobblestone_slab": (0.12, ("minecraft:mossy_cobblestone_slab",)),
    "minecraft:cobblestone_wall": (0.12, ("minecraft:mossy_cobblestone_wall",)),
}
_FLOWERS = (
    "dandelion", "poppy", "azure_bluet", "oxeye_daisy", "cornflower", "allium",
    "red_tulip", "white_tulip", "pink_tulip", "lily_of_the_valley",
)
_SOIL = frozenset({"minecraft:grass_block", "minecraft:dirt", "minecraft:podzol", "minecraft:coarse_dirt"})


def weatherer(seed: int | None = None):
    """Replacer that weathers stone blocks at random (seeded)."""
    rng = random.Random(seed)

    def weather(block: Block) -> Block:
        rule = _WEATHER.get(block.id)
        if rule is None or rng.random() >= rule[0]:
            return block
        return Block(rng.choice(rule[1]), block.states, block.data)

    return weather


@dataclass(frozen=True)
class Garden:
    x: int
    z: int
    plant: str  # block id placed on the ground cell


def planGardens(
    blueprint: Blueprint, free: np.ndarray, seed: int | None = None,
    flowerShare: float = 0.10, grassShare: float = 0.22, bushShare: float = 0.02,
) -> list[Garden]:
    """Plants on ``free`` cells (local grid: unused ground inside the town and its fields)."""
    rng = random.Random(seed)
    ox, oz = blueprint.area.offset.x, blueprint.area.offset.y
    gardens = []
    # Flowers grow in patches: each patch has its own flower, so it looks planted, not noisy.
    patchFlower: dict[tuple[int, int], str] = {}
    for x, z in zip(*np.nonzero(free)):
        x, z = int(x), int(z)
        r = rng.random()
        if r < flowerShare:
            key = (x // 6, z // 6)
            flower = patchFlower.setdefault(key, rng.choice(_FLOWERS))
            gardens.append(Garden(ox + x, oz + z, f"minecraft:{flower}"))
        elif r < flowerShare + grassShare:
            gardens.append(Garden(ox + x, oz + z, "minecraft:short_grass"))
        elif r < flowerShare + grassShare + bushShare:
            gardens.append(Garden(ox + x, oz + z, "bush"))
    return gardens


def buildGardens(editor: Editor, blueprint: Blueprint, gardens: list[Garden], worldSlice) -> int:
    """Plant the gardens where the ground is soil (read from ``worldSlice``); returns planted."""
    ox, oz = blueprint.area.offset.x, blueprint.area.offset.y
    heights = np.asarray(blueprint.heightmap)
    planted = 0
    with placementSettings(editor):
        for garden in gardens:
            y = int(heights[garden.x - ox, garden.z - oz])
            soil = worldSlice.getBlockGlobal(ivec3(garden.x, y - 1, garden.z)).id
            if soil not in _SOIL:
                continue
            if garden.plant == "bush":
                editor.placeBlockGlobal(ivec3(garden.x, y, garden.z), Block("minecraft:oak_leaves", {"persistent": "true"}))
            else:
                editor.placeBlockGlobal(ivec3(garden.x, y, garden.z), Block(garden.plant))
            planted += 1
    return planted


def markUnfinished(blueprint: Blueprint, typeName: str = "chalet") -> int | None:
    """Mark the house farthest from the plaza as still being built; returns its index."""
    plaza = blueprint.squares[0]
    cx = plaza.offset.x + plaza.size.x / 2.0
    cz = plaza.offset.y + plaza.size.y / 2.0
    best, index = -1.0, None
    for i, p in enumerate(blueprint.placements):
        if p.typeName != typeName:
            continue
        mx = p.footprint.offset.x + p.footprint.size.x / 2.0
        mz = p.footprint.offset.y + p.footprint.size.y / 2.0
        d = (mx - cx) ** 2 + (mz - cz) ** 2
        if d > best:
            best, index = d, i
    if index is not None:
        # Its book chest may not be built yet, so it gets no book.
        blueprint.placements[index] = replace(blueprint.placements[index], unfinished=True, book=None)
    return index


def buildScaffolding(editor: Editor, blueprint: Blueprint, index: int) -> None:
    """Scaffolding at the corners of the unfinished house, and its building stock beside it."""
    p = blueprint.placements[index]
    fp = p.footprint
    top = p.position.y + p.unfinishedLayer + 3
    ox, oz = blueprint.area.offset.x, blueprint.area.offset.y
    heights = np.asarray(blueprint.heightmap)
    corners = (
        (fp.offset.x - 1, fp.offset.y - 1), (fp.offset.x + fp.size.x, fp.offset.y - 1),
        (fp.offset.x - 1, fp.offset.y + fp.size.y), (fp.offset.x + fp.size.x, fp.offset.y + fp.size.y),
    )
    sizeX, sizeZ = heights.shape
    roads = blueprint.roadCells()
    with placementSettings(editor):
        for x, z in corners:
            if not (0 <= x - ox < sizeX and 0 <= z - oz < sizeZ) or (x, z) in roads:
                continue
            ground = int(heights[x - ox, z - oz])
            for y in range(ground, top):
                editor.placeBlockGlobal(ivec3(x, y, z), Block("minecraft:scaffolding", {"distance": "0", "bottom": "false"}))
        # A pile of logs by the first corner.
        x, z = corners[0]
        x -= 1
        if 0 <= x - ox < sizeX and 0 <= z - oz < sizeZ and (x, z) not in roads:
            ground = int(heights[x - ox, z - oz])
            editor.placeBlockGlobal(ivec3(x, ground, z), Block("minecraft:oak_log", {"axis": "x"}))
            editor.placeBlockGlobal(ivec3(x, ground + 1, z), Block("minecraft:oak_log", {"axis": "x"}))
