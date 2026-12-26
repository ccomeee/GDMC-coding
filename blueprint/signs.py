"""Signs: a welcome sign outside every city gate and a shop sign beside every trade's door.

* Gate signs stand beside the gate road just outside the wall. The front greets people
  coming in; the back says goodbye to those leaving.
* Shop signs hang on the facade next to the door (wall signs), two or three cells to the
  side, wherever the structure has a solid block there with open air in front of it. An
  entrance without a wall (a gap in a fence) gets a standing sign on the fence post beside it.

Sign text is plain strings (1.21.5+ stores text components as NBT, so a plain string is
literal text; the old JSON-string form would be shown raw). Lines are kept short (a sign line
holds about 15 characters). The tone is light, with kaomoji but no emoji.

``planSigns`` decides where signs go (pure data); ``buildSigns`` places them.
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass

import numpy as np
from gdpc import Block, Editor
from gdpc.vector_tools import ivec3

from nbt_builder import iterBlocksNBT, placementSettings, woodForBiome
from nbt_builder.nbt_builder import _DIRECTION_VECTORS, _placementTransform

from .blueprint import Blueprint
from .walls import Wall

__all__ = ["Sign", "buildSigns", "planSigns"]

# Standing-sign rotation whose front faces each direction.
_ROTATION = {"south": 0, "west": 4, "north": 8, "east": 12}

_SHOP_TEXT = {
    "church": (("~ CHAPEL ~", "All welcome", "(-人-)", ""), ("~ CHAPEL ~", "Quiet please", "(-_-)", "")),
    "bakery": (("BAKERY", "Fresh bread!", "(*´▽`*)", ""), ("BAKERY", "Warm loaves", "(^_^)/", "")),
    "smith": (("SMITHY", "We fix stuff", "ᕦ(ò_ó)ᕤ", ""), ("SMITHY", "Tools mended", "(•_•)b", "")),
    "lumber": (("LUMBER YARD", "Mind the axe!", "(ﾟДﾟ;)", ""), ("LUMBER YARD", "Logs for sale", "(^_^)v", "")),
}
_WELCOME = (
    ("Welcome to", None, "\\(^o^)/", "Mind the mud!"),
    ("Welcome to", None, "(^_^)ノ", "Lanterns lit"),
    ("~ Welcome ~", None, "(・ω・)ノ", "Come on in!"),
)
_GOODBYE = (("Safe travels!", "(^_^)/~", "", ""), ("Come back", "soon!", "(；ω；)/", ""))

# A wall sign needs a sturdy block behind it: anything but these.
_NOT_STURDY = re.compile(
    r"air|void|door|pane|fence|bars|torch|lantern|sign|banner|stairs|slab|_wall$|button"
    r"|carpet|flower|leaves|chain|rail|ladder|vine|pot|candle|lever|plate|glass|bed|chest"
    r"|barrel|bell|grass|fern|scaffolding|water|lava"
)


@dataclass(frozen=True)
class Sign:
    position: ivec3
    block: str                       # e.g. minecraft:oak_sign / minecraft:oak_wall_sign
    states: dict[str, str]
    front: tuple[str, str, str, str]
    back: tuple[str, str, str, str] = ("", "", "", "")


def _snbtLines(lines: tuple[str, ...]) -> str:
    return "[" + ",".join(json.dumps(line, ensure_ascii=False) for line in lines) + "]"


def _data(sign: Sign) -> str:
    return (
        f"{{front_text:{{messages:{_snbtLines(sign.front)}}},"
        f"back_text:{{messages:{_snbtLines(sign.back)}}},is_waxed:1b}}"
    )


def planSigns(
    blueprint: Blueprint,
    wall: Wall | None,
    townName: str,
    taken: np.ndarray,
    wood: str,
    seed: int | None = None,
    lamps: set[tuple[int, int]] = frozenset(),
) -> list[Sign]:
    """Welcome signs at the gates and shop signs beside the trades' doors.

    taken: True where something already stands on the ground (footprints, roads, lamps,
    fields, water...), indexed like ``blueprint.heightmap``; gate signs avoid it and mark
    their cells in it.
    lamps: world XZ of the lantern posts; shop signs keep clear of them.
    """
    rng = random.Random(seed)
    area = blueprint.area
    ox, oz = area.offset.x, area.offset.y
    heights = np.asarray(blueprint.heightmap)
    sizeX, sizeZ = heights.shape
    signs: list[Sign] = []

    # ---- Gate signs ---------------------------------------------------------------------------
    if wall is not None and blueprint.squares:
        plaza = blueprint.squares[0]
        pcx = plaza.offset.x + plaza.size.x // 2
        pcz = plaza.offset.y + plaza.size.y // 2
        blockedCells = set(wall.cells) | {
            (tx + dx, tz + dz) for tx, tz in wall.towers for dx in range(-3, 4) for dz in range(-3, 4)
        }
        side = blueprint.roadWidth // 2 + 1
        for gx, gz in wall.gates:
            dx, dz = gx - pcx, gz - pcz
            out = ("east" if dx > 0 else "west") if abs(dx) >= abs(dz) else ("south" if dz > 0 else "north")
            ux, uz = _DIRECTION_VECTORS[out]
            sx, sz = -uz, ux
            placed = False
            for ahead in (3, 4, 5, 2):
                for s in (side, -side, side + 1, -(side + 1)):
                    x, z = gx + ux * ahead + sx * s, gz + uz * ahead + sz * s
                    lx, lz = x - ox, z - oz
                    if not (0 <= lx < sizeX and 0 <= lz < sizeZ) or taken[lx, lz] or (x, z) in blockedCells:
                        continue
                    front = list(rng.choice(_WELCOME))
                    front[1] = townName
                    signs.append(Sign(
                        ivec3(x, int(heights[lx, lz]), z), f"minecraft:{wood}_sign",
                        {"rotation": str(_ROTATION[out])}, tuple(front), rng.choice(_GOODBYE),
                    ))
                    taken[lx, lz] = True
                    placed = True
                    break
                if placed:
                    break

    # ---- Shop signs ---------------------------------------------------------------------------
    for p in blueprint.placements:
        texts = _SHOP_TEXT.get(p.typeName)
        if texts is None or p.unfinished:
            continue
        info = p.info
        transform = _placementTransform(info.size, p.position, p.rotation)
        grid = {
            (w.x, w.y, w.z): b.id
            for pos, b in iterBlocksNBT(info.struct)
            for w in (transform * pos,)
        }
        door = transform * info.entrance.pos
        fx, fz = _DIRECTION_VECTORS[p.entranceDirection]
        sx, sz = -fz, fx
        y = door.y + 1
        placed = False
        for k in (2, -2, 3, -3):
            back = (door.x + sx * k, y, door.z + sz * k)
            front = (back[0] + fx, y, back[2] + fz)
            behind = grid.get(back)
            if behind is None or _NOT_STURDY.search(behind.split(":")[-1]):
                continue
            ahead = grid.get(front)
            if ahead is not None and ahead not in ("minecraft:air", "minecraft:structure_void"):
                continue
            if ahead is None and (front[0], front[2]) in lamps:
                continue
            signWood = woodForBiome(p.biome, default=wood) if p.biome and not p.keepWood else wood
            signs.append(Sign(
                ivec3(*front), f"minecraft:{signWood}_wall_sign",
                {"facing": p.entranceDirection}, rng.choice(texts),
            ))
            placed = True
            break
        if placed:
            continue
        # No wall beside the entrance (e.g. a gap in a garden fence): stand the sign on top of
        # the fence post next to the opening instead.
        for k in (1, -1, 2, -2, 3, -3):
            post = (door.x + sx * k, door.y, door.z + sz * k)
            postId = grid.get(post, "")
            top = (post[0], door.y + 1, post[2])
            if not postId.endswith("_fence") or grid.get(top, "minecraft:air") not in ("minecraft:air", "minecraft:structure_void"):
                continue
            signWood = woodForBiome(p.biome, default=wood) if p.biome and not p.keepWood else wood
            signs.append(Sign(
                ivec3(*top), f"minecraft:{signWood}_sign",
                {"rotation": str(_ROTATION[p.entranceDirection])}, rng.choice(texts),
            ))
            break
    return signs


def buildSigns(editor: Editor, signs: list[Sign]) -> None:
    with placementSettings(editor):
        for sign in signs:
            editor.placeBlockGlobal(sign.position, Block(sign.block, sign.states, data=_data(sign)))
