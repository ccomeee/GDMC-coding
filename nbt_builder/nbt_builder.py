"""Build Minecraft structure-block ``.nbt`` files into the world through GDMC-HTTP.

Pipeline
--------
1. ``loadStructureNBT``      read the gzip'd NBT file.
2. ``iterBlocksNBT``         palette + blocks  -> ``(relative pos, gdpc Block)``.
3. ``makeReplacer``          optional block swaps (biome wood, user mapping).
4. ``_placementTransform``   rotation + translation so that the structure's minimum
                             corner always lands on ``position``.
5. ``fillFoundation``        fill the gap between terrain and the structure's floor.
6. ``placeBlocksNBT``        buffered placement, block updates off.
7. ``summonEntitiesNBT``     item frames, paintings, ... rotated with the structure.

Entrance alignment (``facing=``)
--------------------------------
``findEntranceNBT`` locates a structure's entrance so every building can be placed with
its entrance pointing the same way:

* If an outer fence encloses the structure, the entrance is the fence gate or the gap in
  that fence ring (the fence wins over the house door).
* Otherwise it is the exterior door, i.e. the door whose one side is reachable from the
  structure's border through open cells.

Example
-------
    from gdpc import Editor
    from nbt_builder import buildNBT

    editor = Editor(buffering=True)
    buildNBT(editor, "building/chalet1/chalet_1.nbt", (100, 64, 200), facing="south")

Why not gdpc's built-in helpers
-------------------------------
gdpc 8.1.0 ships ``gdpc.nbt_tools.nbtToSnbt`` and ``Block.fromBlockStateTag``, but
``nbtToSnbt`` never quotes compound keys. Since 1.20.5, item data contains keys such as
``components:{"minecraft:lore":[...]}``; without quotes the SNBT is invalid and the server
rejects it. ``Block.fromBlockStateTag`` uses ``nbtToSnbt`` internally, so it has the same
problem. ``gdpc.interface.placeStructure`` would let the server place the whole file, but
this module intentionally parses and transforms the data itself.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter, deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from gdpc import Block, Editor
from gdpc.transform import Transform
from gdpc.vector_tools import Box, ivec3
from nbt import nbt

__all__ = [
    "groundLayersNBT",
    "AIR_BLOCKS",
    "CONTAINER_SLOTS",
    "DIRECTIONS",
    "Entrance",
    "ExtraItems",
    "Replacer",
    "StructureEntity",
    "buildFromNBT",
    "buildNBT",
    "chainReplacers",
    "closeDoor",
    "dominantWoodNBT",
    "entitySummonCommand",
    "fillFoundation",
    "findEntranceNBT",
    "getStructureBox",
    "getStructureSizeNBT",
    "iterBlocksNBT",
    "iterEntitiesNBT",
    "loadStructureNBT",
    "makeReplacer",
    "mappingReplacer",
    "placeBlocksNBT",
    "placementSettings",
    "rotationForFacing",
    "summonEntitiesNBT",
    "toSNBT",
    "woodForBiome",
    "woodSwapper",
]

AIR_BLOCKS = frozenset({"minecraft:air", "minecraft:cave_air", "minecraft:void_air"})
STRUCTURE_VOID = "minecraft:structure_void"

# Keys dropped from block-entity data: the id is already the palette name, and x/y/z/keepPacked
# refer to the world the structure was saved in.
_BLOCK_ENTITY_SKIP = frozenset({"x", "y", "z", "id", "keepPacked"})
# Keys dropped from entity data: id and Pos go into the summon command itself, and a
# duplicated UUID makes the summon fail.
_ENTITY_SKIP = frozenset({"id", "Pos", "UUID", "UUIDMost", "UUIDLeast"})

# Horizontal directions in gdpc rotation order: Transform(rotation=1) turns each one into the
# next (south -> west -> north -> east), which is clockwise seen from above.
DIRECTIONS = ("south", "west", "north", "east")

# Blocks that make up natural ground: bottom layers mostly made of these are the
# structure's own terrain (see groundLayersNBT).
GROUND_BLOCKS = frozenset(f"minecraft:{name}" for name in (
    "grass_block", "dirt", "coarse_dirt", "rooted_dirt", "podzol", "mycelium", "farmland",
    "dirt_path", "mud", "moss_block", "sand", "red_sand", "gravel", "snow_block", "clay",
))
GROUND_LAYER_SHARE = 0.4  # share of a full layer that must be ground blocks
_DIRECTION_VECTORS = {"south": (0, 1), "west": (-1, 0), "north": (0, -1), "east": (1, 0)}


# ---- NBT -> SNBT --------------------------------------------------------------------------

_PLAIN_KEY = re.compile(r"^[A-Za-z0-9._+\-]+$")


def _snbtKey(key: str) -> str:
    """Return ``key`` as written in SNBT, quoting it when it contains other characters."""
    return key if _PLAIN_KEY.match(key) else json.dumps(key, ensure_ascii=False)


def _floatSNBT(value: float) -> str:
    """Shortest decimal that round-trips as float32 (``0.1f``, not ``0.10000000149f``).

    ``str`` is required: an f-string formats a numpy float32 as a Python float.
    """
    return f"{str(np.float32(value))}f"


def _signedByte(value: int) -> int:
    """NBT byte arrays are read as unsigned bytes; SNBT bytes are signed."""
    return value - 256 if value > 127 else value


def toSNBT(tag) -> str:
    """Convert an NBT tag to its SNBT text form."""
    # Array types first: they are not subclasses of the scalar types, but keep them explicit.
    if isinstance(tag, nbt.TAG_Byte_Array):
        return "[B;" + ",".join(f"{_signedByte(v)}b" for v in tag.value) + "]"
    if isinstance(tag, nbt.TAG_Int_Array):
        return "[I;" + ",".join(str(v) for v in tag.value) + "]"
    if isinstance(tag, nbt.TAG_Long_Array):
        return "[L;" + ",".join(f"{v}L" for v in tag.value) + "]"
    if isinstance(tag, nbt.TAG_Compound):
        return _compoundToSNBT(tag, skip=frozenset()) or "{}"
    if isinstance(tag, nbt.TAG_List):
        return "[" + ",".join(toSNBT(child) for child in tag.tags) + "]"
    if isinstance(tag, nbt.TAG_String):
        return json.dumps(tag.value, ensure_ascii=False)
    if isinstance(tag, nbt.TAG_Byte):
        return f"{tag.value}b"
    if isinstance(tag, nbt.TAG_Short):
        return f"{tag.value}s"
    if isinstance(tag, nbt.TAG_Long):
        return f"{tag.value}L"
    if isinstance(tag, nbt.TAG_Int):
        return str(tag.value)
    if isinstance(tag, nbt.TAG_Float):
        return _floatSNBT(tag.value)
    if isinstance(tag, nbt.TAG_Double):
        return f"{float(tag.value)!r}d"
    msg = f"Unsupported NBT tag type: {type(tag).__name__}"
    raise TypeError(msg)


def _compoundToSNBT(
    tag: nbt.TAG_Compound,
    skip: set[str] | frozenset[str],
    override: dict[str, str] | None = None,
) -> str | None:
    """Convert a compound to SNBT, dropping ``skip`` keys and replacing ``override`` keys.

    ``override`` maps keys to values that are already SNBT; keys missing from ``tag`` are
    appended. Returns None when nothing is left (e.g. a bed whose data is only ``id``).
    """
    pending = dict(override or {})
    parts: list[str] = []
    for child in tag.tags:
        if child.name in skip:
            continue
        value = pending.pop(child.name) if child.name in pending else toSNBT(child)
        parts.append(f"{_snbtKey(child.name)}:{value}")
    parts.extend(f"{_snbtKey(key)}:{value}" for key, value in pending.items())
    if not parts:
        return None
    return "{" + ",".join(parts) + "}"


# ---- Reading structure NBT ----------------------------------------------------------------

def loadStructureNBT(path: str | Path) -> nbt.NBTFile:
    """Read a structure-block ``.nbt`` file (gzip is handled by the NBT library)."""
    path = Path(path)
    if not path.is_file():
        msg = f"Structure file not found: {path}"
        raise FileNotFoundError(msg)
    return nbt.NBTFile(str(path))


def getStructureSizeNBT(struct: nbt.NBTFile) -> ivec3:
    """Return the structure size as ``ivec3(x, y, z)``."""
    return ivec3(*(int(t.value) for t in struct["size"]))


def _paletteEntries(struct: nbt.NBTFile, paletteIndex: int) -> list[tuple[str, dict[str, str]]]:
    """Parse the palette once into ``(name, properties)`` pairs."""
    if "palette" in struct:
        palette = struct["palette"]
    elif "palettes" in struct:
        palettes = struct["palettes"]
        if not 0 <= paletteIndex < len(palettes):
            msg = f"paletteIndex {paletteIndex} out of range (structure has {len(palettes)})"
            raise IndexError(msg)
        palette = palettes[paletteIndex]
    else:
        msg = "Structure has neither 'palette' nor 'palettes'"
        raise ValueError(msg)

    entries: list[tuple[str, dict[str, str]]] = []
    for entry in palette:
        properties = (
            {key: value.value for key, value in entry["Properties"].items()}
            if "Properties" in entry
            else {}
        )
        entries.append((entry["Name"].value, properties))
    return entries


def _iterRawBlocks(
    struct: nbt.NBTFile, paletteIndex: int,
) -> Iterator[tuple[ivec3, str, dict[str, str], nbt.TAG_Compound]]:
    """Yield ``(pos, name, shared properties dict, raw block entry)`` for every block."""
    palette = _paletteEntries(struct, paletteIndex)
    for entry in struct["blocks"]:
        name, properties = palette[entry["state"].value]
        yield ivec3(*(int(t.value) for t in entry["pos"])), name, properties, entry


# Number of inventory slots of the containers that can receive extra items.
CONTAINER_SLOTS = {"minecraft:chest": 27, "minecraft:trapped_chest": 27, "minecraft:barrel": 27}

ExtraItems = dict[tuple[int, int, int], list[str]]
"""Relative block position -> item compounds in SNBT, *without* ``Slot``, e.g.
``'{id:"minecraft:written_book",count:1,components:{...}}'``."""


def _containerDataWithItems(
    pos: ivec3, name: str, tag: nbt.TAG_Compound | None, items: list[str],
) -> str:
    """Block-entity SNBT of a container with ``items`` added to its free slots.

    The structure's own NBT is not modified, so one loaded structure can be built many times.
    """
    size = CONTAINER_SLOTS.get(name)
    if size is None:
        msg = f"Cannot add items at {tuple(pos)}: {name} is not one of {sorted(CONTAINER_SLOTS)}"
        raise ValueError(msg)
    existing = list(tag["Items"].tags) if tag is not None and "Items" in tag else []
    used = {int(item["Slot"].value) for item in existing if "Slot" in item}
    free = [slot for slot in range(size) if slot not in used]
    if len(items) > len(free):
        msg = f"{name} at {tuple(pos)} has {len(free)} free slots, {len(items)} items requested"
        raise ValueError(msg)
    for item in items:
        if not item.startswith("{") or not item.endswith("}"):
            msg = f"Item must be an SNBT compound: {item!r}"
            raise ValueError(msg)
    added = [f"{{Slot:{slot}b,{item[1:]}" if item != "{}" else f"{{Slot:{slot}b}}"
             for slot, item in zip(free, items)]
    itemsSNBT = "[" + ",".join([toSNBT(item) for item in existing] + added) + "]"
    if tag is None:
        return f"{{Items:{itemsSNBT}}}"
    return _compoundToSNBT(tag, _BLOCK_ENTITY_SKIP, {"Items": itemsSNBT}) or "{}"


def iterBlocksNBT(
    struct: nbt.NBTFile, paletteIndex: int = 0, extraItems: ExtraItems | None = None,
) -> Iterator[tuple[ivec3, Block]]:
    """Yield ``(relative position, Block)`` for every block in the structure.

    extraItems: items to add to containers, keyed by relative position (see ``ExtraItems``).
                An empty lectern takes exactly one written book, which is put on its stand.
    """
    pending = dict(extraItems or {})
    for pos, name, properties, entry in _iterRawBlocks(struct, paletteIndex):
        tag = entry["nbt"] if "nbt" in entry else None
        items = pending.pop((pos.x, pos.y, pos.z), None)
        if items is not None and name == "minecraft:lectern":
            # A lectern holds one book, shown open on its stand.
            if len(items) != 1 or properties.get("has_book") == "true":
                msg = f"lectern at {tuple(pos)} takes exactly one book and must be empty; got {len(items)} items"
                raise ValueError(msg)
            properties = {**properties, "has_book": "true"}
            data = f"{{Book:{items[0]},Page:0}}"
        elif items is not None:
            data = _containerDataWithItems(pos, name, tag, items)
        else:
            data = _compoundToSNBT(tag, _BLOCK_ENTITY_SKIP) if tag is not None else None
        # Copy the states: the palette dict is shared by every block using that entry.
        yield pos, Block(name, dict(properties), data)
    if pending:
        msg = f"extraItems positions not in the structure: {sorted(pending)}"
        raise ValueError(msg)


@dataclass
class StructureEntity:
    """One entity of a structure, with its raw NBT kept for rotation at summon time."""

    pos: tuple[float, float, float]
    blockPos: ivec3
    id: str
    tag: nbt.TAG_Compound


def iterEntitiesNBT(struct: nbt.NBTFile) -> Iterator[StructureEntity]:
    """Yield the structure's entities; entries without ``nbt`` or ``nbt.id`` are skipped."""
    if "entities" not in struct:
        return
    for entry in struct["entities"]:
        if "nbt" not in entry or "id" not in entry["nbt"]:
            continue
        pos = tuple(float(t.value) for t in entry["pos"])
        if "blockPos" in entry:
            blockPos = ivec3(*(int(t.value) for t in entry["blockPos"]))
        else:
            blockPos = ivec3(*(math.floor(v) for v in pos))
        yield StructureEntity(pos, blockPos, entry["nbt"]["id"].value, entry["nbt"])


# ---- Block replacement --------------------------------------------------------------------

Replacer = Callable[[Block], "Block | None"]

# Longer names first so that "dark_oak_planks" is not matched as "oak".
WOOD_TYPES = (
    "dark_oak", "pale_oak", "oak", "spruce", "birch", "jungle",
    "acacia", "mangrove", "cherry", "crimson", "warped", "bamboo",
)
_WOOD_PATTERN = re.compile(rf"^minecraft:(stripped_)?({'|'.join(WOOD_TYPES)})_([a-z_]+)$")
# Suffixes that exist for every wood type. Anything else not handled below (roots, mosaic,
# fungus, nylium, ...) is left untouched so that no non-existent id is ever produced.
_COMMON_WOOD_SUFFIXES = frozenset({
    "planks", "stairs", "slab", "fence", "fence_gate", "door", "trapdoor", "button",
    "pressure_plate", "sign", "wall_sign", "hanging_sign", "wall_hanging_sign", "shelf",
})
_NETHER_WOODS = frozenset({"crimson", "warped"})
_LEAVES_WOODS = frozenset(WOOD_TYPES) - _NETHER_WOODS - {"bamboo"}
_SAPLING_WOODS = _LEAVES_WOODS - {"mangrove"}  # mangrove grows from a propagule


def _woodSuffix(suffix: str, target: str, stripped: bool) -> str | None:
    """Return the suffix used by ``target`` for ``suffix``, or None if it has no equivalent."""
    if suffix in _COMMON_WOOD_SUFFIXES:
        return suffix
    if suffix in ("log", "stem", "block"):
        if target in _NETHER_WOODS:
            return "stem"
        return "block" if target == "bamboo" else "log"
    if suffix in ("wood", "hyphae"):
        if target in _NETHER_WOODS:
            return "hyphae"
        return None if target == "bamboo" else "wood"
    if suffix == "leaves" and not stripped:
        return suffix if target in _LEAVES_WOODS else None
    if suffix == "sapling" and not stripped:
        return suffix if target in _SAPLING_WOODS else None
    return None


def _validateWood(wood: str) -> None:
    if wood not in WOOD_TYPES:
        msg = f"Unknown wood type {wood!r}; expected one of {WOOD_TYPES}"
        raise ValueError(msg)


def woodSwapper(target: str, source: str | list[str] | None = None) -> Replacer:
    """Return a replacer that turns wooden blocks into ``target`` wood.

    ``source`` restricts which wood types are swapped (None = all). States and block-entity
    data are kept. Blocks without a ``target`` equivalent are returned unchanged.
    """
    _validateWood(target)
    sources: frozenset[str] | None = None
    if source is not None:
        sources = frozenset([source] if isinstance(source, str) else source)
        for wood in sources:
            _validateWood(wood)

    def replace(block: Block) -> Block:
        match = _WOOD_PATTERN.match(block.id or "")
        if match is None:
            return block
        stripped, wood, suffix = match.groups()
        if wood == target or (sources is not None and wood not in sources):
            return block
        newSuffix = _woodSuffix(suffix, target, stripped is not None)
        if newSuffix is None:
            return block
        newId = f"minecraft:{stripped or ''}{target}_{newSuffix}"
        return Block(newId, dict(block.states), block.data)

    return replace


def _namespaced(blockId: str) -> str:
    return blockId if ":" in blockId else f"minecraft:{blockId}"


def mappingReplacer(mapping: dict[str, str]) -> Replacer:
    """Return a replacer that swaps ids by ``{old: new}``, keeping states and data."""
    table = {_namespaced(old): _namespaced(new) for old, new in mapping.items()}

    def replace(block: Block) -> Block:
        newId = table.get(block.id or "")
        if newId is None:
            return block
        return Block(newId, dict(block.states), block.data)

    return replace


def closeDoor(block: Block) -> Block:
    """Replacer: a door (``*_door``) saved open becomes closed; any other block is unchanged."""
    if not block.id.endswith("_door") or block.states.get("open") != "true":
        return block
    return Block(block.id, {**block.states, "open": "false"}, block.data)


def chainReplacers(*replacers: Replacer) -> Replacer:
    """Apply replacers in order; a None result stops the chain (the block is skipped)."""

    def replace(block: Block) -> Block | None:
        current: Block | None = block
        for replacer in replacers:
            current = replacer(current)
            if current is None:
                return None
        return current

    return replace


# Matched in order against the biome id; the first keyword found wins.
BIOME_WOOD: tuple[tuple[str, str], ...] = (
    ("pale_garden", "pale_oak"),
    ("dark_forest", "dark_oak"),
    ("mangrove", "mangrove"),
    ("cherry", "cherry"),
    ("bamboo_jungle", "bamboo"),
    ("jungle", "jungle"),
    ("savanna", "acacia"),
    ("birch", "birch"),
    ("taiga", "spruce"),
    ("snowy", "spruce"),
    ("frozen", "spruce"),
    ("grove", "spruce"),
    ("windswept", "spruce"),
    ("crimson", "crimson"),
    ("warped", "warped"),
)


def dominantWoodNBT(struct: nbt.NBTFile, paletteIndex: int = 0) -> str | None:
    """The wood type (see ``WOOD_TYPES``) used by the most blocks, or None without wood."""
    counts: dict[str, int] = {}
    for _, name, _, _ in _iterRawBlocks(struct, paletteIndex):
        match = _WOOD_PATTERN.match(name)
        if match is not None:
            counts[match.group(2)] = counts.get(match.group(2), 0) + 1
    return max(counts, key=lambda wood: counts[wood]) if counts else None


def woodForBiome(biome: str, default: str | None = "oak") -> str | None:
    """Return the wood type matching ``biome``, or ``default`` if no keyword matches."""
    for keyword, wood in BIOME_WOOD:
        if keyword in biome:
            return wood
    return default


def makeReplacer(
    biome: str | None = None,
    replace: Replacer | dict[str, str] | None = None,
) -> Replacer | None:
    """Combine biome wood swapping and the user's ``replace`` into one replacer (or None)."""
    replacers: list[Replacer] = []
    if biome is not None:
        wood = woodForBiome(biome, default=None)
        if wood is not None:  # e.g. plains: keep the structure's original design
            replacers.append(woodSwapper(wood))
    if replace is not None:
        replacers.append(mappingReplacer(replace) if isinstance(replace, dict) else replace)
    if not replacers:
        return None
    return replacers[0] if len(replacers) == 1 else chainReplacers(*replacers)


# ---- Rotation and placement ---------------------------------------------------------------

def _placementTransform(size: ivec3, position: ivec3, rotation: int) -> Transform:
    """Return a transform whose rotated structure has its minimum corner at ``position``."""
    rotationOnly = Transform(rotation=rotation)
    corners = [
        rotationOnly * ivec3(x, 0, z)
        for x in (0, size.x - 1)
        for z in (0, size.z - 1)
    ]
    minX = min(c.x for c in corners)
    minZ = min(c.z for c in corners)
    return Transform(translation=ivec3(*position) - ivec3(minX, 0, minZ), rotation=rotation)


def getStructureBox(size: ivec3, transform: Transform) -> Box:
    """Return the world-space box covered by the structure under ``transform``."""
    a = transform * ivec3(0, 0, 0)
    b = transform * (size - 1)
    return Box.between(
        ivec3(min(a.x, b.x), min(a.y, b.y), min(a.z, b.z)),
        ivec3(max(a.x, b.x), max(a.y, b.y), max(a.z, b.z)),
    )


# ---- Entrance detection -------------------------------------------------------------------

@dataclass
class Entrance:
    """A structure's entrance: which side it faces, where it is and what defined it."""

    direction: str      # one of DIRECTIONS: the outward direction of the entrance
    pos: ivec3          # relative position of the door / fence opening
    source: str         # "fence" or "door"


# Blocks a player can walk through (used to tell outside from inside around doors).
_PASSABLE = re.compile(
    r"^minecraft:("
    r".*_carpet|.*_pressure_plate|.*_button|.*torch|.*_sign|.*_banner|.*rail|.*_sapling"
    r"|.*_tulip|short_grass|tall_grass|fern|large_fern|dead_bush|bush|firefly_bush"
    r"|short_dry_grass|tall_dry_grass|dandelion|poppy|blue_orchid|allium|azure_bluet"
    r"|oxeye_daisy|cornflower|lily_of_the_valley|sunflower|lilac|rose_bush|peony"
    r"|pink_petals|leaf_litter|wildflowers|snow|vine|ladder|lever|tripwire|redstone_wire"
    r")$"
)
# Minimum share of the fence bounding rectangle's perimeter that must be fence for the
# fences to count as an outer enclosure (decorative fence posts stay far below this).
_FENCE_ENCLOSURE_COVERAGE = 0.6
# The enclosure must cover at least this share of the structure footprint, so a small pen
# next to the house does not count as the outer fence.
_FENCE_MIN_FOOTPRINT_SHARE = 0.5
# An outer fence stands on the ground: at most this many layers above the lowest solid layer
# (balcony and roof railings are ignored).
_FENCE_MAX_HEIGHT_ABOVE_BASE = 2
_MIN_FENCE_CELLS = 8


def _isFence(name: str) -> bool:
    return name.endswith("_fence")


def _isFenceGate(name: str) -> bool:
    return name.endswith("_fence_gate")


def _isDoor(name: str) -> bool:
    return name.endswith("_door")


def _isOpen(name: str | None) -> bool:
    """Whether a cell can be walked through. ``None`` means no block (structure void)."""
    return (
        name is None
        or name in AIR_BLOCKS
        or name == STRUCTURE_VOID
        or _PASSABLE.match(name) is not None
    )


def _sideOfPerimeter(x: int, z: int, minX: int, maxX: int, minZ: int, maxZ: int) -> str | None:
    """Side of a non-corner perimeter cell of the rectangle, or None for corners/inside."""
    onX = x in (minX, maxX)
    onZ = z in (minZ, maxZ)
    if onX == onZ:  # corner (both) or interior (neither)
        return None
    if onZ:
        return "north" if z == minZ else "south"
    return "west" if x == minX else "east"


def _fenceEntrance(grid: dict[tuple[int, int, int], str], size: ivec3) -> Entrance | None:
    """Find the gate or gap of an outer fence ring, checking the lowest fence layer first."""
    solidLayers = [y for (_, y, _), name in grid.items() if not _isOpen(name)]
    if not solidLayers:
        return None
    maxFenceY = min(solidLayers) + _FENCE_MAX_HEIGHT_ABOVE_BASE

    layers: dict[int, dict[tuple[int, int], str]] = {}
    for (x, y, z), name in grid.items():
        if y <= maxFenceY and (_isFence(name) or _isFenceGate(name)):
            layers.setdefault(y, {})[x, z] = name

    for y in sorted(layers):
        cells = layers[y]
        if len(cells) < _MIN_FENCE_CELLS:
            continue
        xs = [x for x, _ in cells]
        zs = [z for _, z in cells]
        minX, maxX, minZ, maxZ = min(xs), max(xs), min(zs), max(zs)
        if maxX - minX < 2 or maxZ - minZ < 2:
            continue
        enclosedArea = (maxX - minX + 1) * (maxZ - minZ + 1)
        if enclosedArea < _FENCE_MIN_FOOTPRINT_SHARE * size.x * size.z:
            continue
        perimeter = [
            (x, z)
            for x in range(minX, maxX + 1)
            for z in range(minZ, maxZ + 1)
            if x in (minX, maxX) or z in (minZ, maxZ)
        ]
        covered = sum(1 for cell in perimeter if cell in cells)
        if covered / len(perimeter) < _FENCE_ENCLOSURE_COVERAGE:
            continue

        gates: dict[str, list[tuple[int, int]]] = {}
        gaps: dict[str, list[tuple[int, int]]] = {}
        for x, z in perimeter:
            side = _sideOfPerimeter(x, z, minX, maxX, minZ, maxZ)
            if side is None:
                continue
            name = cells.get((x, z))
            if name is not None and _isFenceGate(name):
                gates.setdefault(side, []).append((x, z))
            elif name is None and (_isOpen(grid.get((x, y, z))) or _isDoor(grid.get((x, y, z), ""))):
                gaps.setdefault(side, []).append((x, z))

        openings = gates or gaps
        if not openings:
            continue  # closed ring: try a higher layer, then fall back to doors
        side = max(openings, key=lambda s: len(openings[s]))
        sideCells = sorted(openings[side])
        x, z = sideCells[len(sideCells) // 2]
        return Entrance(side, ivec3(x, y, z), "fence")
    return None


def _outsideCells(
    grid: dict[tuple[int, int, int], str], size: ivec3, y: int,
) -> set[tuple[int, int]]:
    """Open cells of layer ``y`` reachable from the structure's border (2D flood fill)."""
    def isOpen(x: int, z: int) -> bool:
        return _isOpen(grid.get((x, y, z)))

    queue: deque[tuple[int, int]] = deque(
        (x, z)
        for x in range(size.x)
        for z in range(size.z)
        if (x in (0, size.x - 1) or z in (0, size.z - 1)) and isOpen(x, z)
    )
    outside = set(queue)
    while queue:
        x, z = queue.popleft()
        for dx, dz in _DIRECTION_VECTORS.values():
            nx, nz = x + dx, z + dz
            if 0 <= nx < size.x and 0 <= nz < size.z and (nx, nz) not in outside and isOpen(nx, nz):
                outside.add((nx, nz))
                queue.append((nx, nz))
    return outside


def _solidCountToEdge(
    grid: dict[tuple[int, int, int], str], size: ivec3, pos: ivec3, direction: str,
) -> tuple[int, int]:
    """``(non-open blocks, distance)`` from ``pos`` to the structure edge along ``direction``."""
    dx, dz = _DIRECTION_VECTORS[direction]
    x, z, solid, distance = pos.x + dx, pos.z + dz, 0, 0
    while 0 <= x < size.x and 0 <= z < size.z:
        solid += not _isOpen(grid.get((x, pos.y, z)))
        distance += 1
        x, z = x + dx, z + dz
    return solid, distance


def _doorEntrance(grid: dict[tuple[int, int, int], str], states: dict[tuple[int, int, int], dict[str, str]],
                  size: ivec3) -> Entrance | None:
    """Find the exterior door: one side reachable from outside, the other side not."""
    doors = [
        (ivec3(*pos), states[pos]["facing"])
        for pos, name in grid.items()
        if _isDoor(name) and states[pos].get("half", "lower") == "lower" and "facing" in states[pos]
    ]
    if not doors:
        return None

    outsideByLayer: dict[int, set[tuple[int, int]]] = {}
    candidates: list[Entrance] = []
    for pos, facing in doors:
        if pos.y not in outsideByLayer:
            outsideByLayer[pos.y] = _outsideCells(grid, size, pos.y)
        outside = outsideByLayer[pos.y]
        opposite = DIRECTIONS[(DIRECTIONS.index(facing) + 2) % 4]
        exterior = []
        for direction in (facing, opposite):
            dx, dz = _DIRECTION_VECTORS[direction]
            nx, nz = pos.x + dx, pos.z + dz
            inBounds = 0 <= nx < size.x and 0 <= nz < size.z
            if not inBounds or (nx, nz) in outside:
                exterior.append(direction)
        if len(exterior) == 1:  # both or neither side outside: not a house entrance
            candidates.append(Entrance(exterior[0], pos, "door"))

    if candidates:
        votes = Counter(c.direction for c in candidates)
        best = max(votes.values())
        return min(
            (c for c in candidates if votes[c.direction] == best),
            key=lambda c: (c.pos.y, c.pos.x, c.pos.z),
        )

    # No door touches the outside (e.g. an enclosed courtyard): pick the side of the lowest
    # door that has the fewest blocks between it and the structure edge.
    pos, facing = min(doors, key=lambda d: (d[0].y, d[0].x, d[0].z))
    opposite = DIRECTIONS[(DIRECTIONS.index(facing) + 2) % 4]
    direction = min((facing, opposite), key=lambda d: _solidCountToEdge(grid, size, pos, d))
    return Entrance(direction, pos, "door")


def findEntranceNBT(struct: nbt.NBTFile, paletteIndex: int = 0) -> Entrance | None:
    """Locate the structure's entrance (outer fence opening first, then exterior door).

    Returns None when the structure has neither an enclosing fence with an opening nor a door.
    """
    grid: dict[tuple[int, int, int], str] = {}
    states: dict[tuple[int, int, int], dict[str, str]] = {}
    for pos, name, properties, _ in _iterRawBlocks(struct, paletteIndex):
        if name == STRUCTURE_VOID:
            continue
        key = (pos.x, pos.y, pos.z)
        grid[key] = name
        states[key] = properties
    size = getStructureSizeNBT(struct)
    return _fenceEntrance(grid, size) or _doorEntrance(grid, states, size)


def rotationForFacing(entranceDirection: str, facing: str) -> int:
    """Rotation (0-3) that turns ``entranceDirection`` into ``facing``."""
    for direction in (entranceDirection, facing):
        if direction not in DIRECTIONS:
            msg = f"Unknown direction {direction!r}; expected one of {DIRECTIONS}"
            raise ValueError(msg)
    return (DIRECTIONS.index(facing) - DIRECTIONS.index(entranceDirection)) % 4


# ---- Entity rotation ----------------------------------------------------------------------

def _rotXZ(x: float, z: float, rotation: int) -> tuple[float, float]:
    """Rotate ``(x, z)`` the same way gdpc does: rotation 1 maps (x, z) to (-z, x)."""
    for _ in range(rotation % 4):
        x, z = -z, x
    return x, z


# 3D Facing used by item frames: 0 down, 1 up, 2 north, 3 south, 4 west, 5 east.
_FACING_3D_TO_DIRECTION = {2: "north", 3: "south", 4: "west", 5: "east"}
_DIRECTION_TO_FACING_3D = {d: v for v, d in _FACING_3D_TO_DIRECTION.items()}
_FACING_3D_ENTITIES = frozenset({"minecraft:item_frame", "minecraft:glow_item_frame"})


def _rotateFacing(value: int, rotation: int, is3D: bool) -> int:
    """Rotate a Facing value; 2D values are 0 south, 1 west, 2 north, 3 east."""
    if not is3D:
        return (value + rotation) % 4
    direction = _FACING_3D_TO_DIRECTION.get(value)
    if direction is None:  # up / down do not change with a horizontal rotation
        return value
    return _DIRECTION_TO_FACING_3D[DIRECTIONS[(DIRECTIONS.index(direction) + rotation) % 4]]


def _fmtCoord(value: float) -> str:
    text = f"{value:.6f}".rstrip("0").rstrip(".")
    return "0" if text in ("-0", "") else text


def entitySummonCommand(ent: StructureEntity, transform: Transform, rotation: int) -> str:
    """Build the ``summon`` command for ``ent`` placed with ``transform``."""
    rotation %= 4
    tag = ent.tag

    # Position: rotate the integer cell with the transform and the in-cell offset around the
    # cell centre, matching how blocks rotate (wall-mounted frames stay on their wall).
    cell = ivec3(*(math.floor(v) for v in ent.pos))
    worldCell = transform * cell
    offsetX, offsetZ = _rotXZ(ent.pos[0] - cell.x - 0.5, ent.pos[2] - cell.z - 0.5, rotation)
    x = worldCell.x + 0.5 + offsetX
    y = worldCell.y + (ent.pos[1] - cell.y)
    z = worldCell.z + 0.5 + offsetZ

    override: dict[str, str] = {}
    if "Rotation" in tag and len(tag["Rotation"]) == 2:
        yaw = (tag["Rotation"][0].value + 90.0 * rotation) % 360.0
        pitch = tag["Rotation"][1].value
        override["Rotation"] = f"[{_floatSNBT(yaw)},{_floatSNBT(pitch)}]"
    if "Motion" in tag and len(tag["Motion"]) == 3:
        mx, mz = _rotXZ(tag["Motion"][0].value, tag["Motion"][2].value, rotation)
        mx, mz = mx + 0.0, mz + 0.0  # turn -0.0 into 0.0
        override["Motion"] = f"[{float(mx)!r}d,{float(tag['Motion'][1].value)!r}d,{float(mz)!r}d]"
    is3D = ent.id in _FACING_3D_ENTITIES
    for key in ("Facing", "facing"):
        if key in tag:
            override[key] = f"{_rotateFacing(tag[key].value, rotation, is3D)}b"

    # Hanging entities store the block they hang in as absolute coordinates of the world the
    # structure was saved in; recompute it from the relative blockPos.
    worldBlock = transform * ent.blockPos
    if "block_pos" in tag:
        override["block_pos"] = f"[I;{worldBlock.x},{worldBlock.y},{worldBlock.z}]"
    for key, value in (("TileX", worldBlock.x), ("TileY", worldBlock.y), ("TileZ", worldBlock.z)):
        if key in tag:
            override[key] = str(value)

    data = _compoundToSNBT(tag, _ENTITY_SKIP, override) or ""
    return f"summon {ent.id} {_fmtCoord(x)} {_fmtCoord(y)} {_fmtCoord(z)} {data}".rstrip()


# ---- Build steps --------------------------------------------------------------------------

def _flushAndWait(editor: Editor) -> None:
    """Send the block buffer and, with multithreading, wait until it has been sent."""
    editor.flushBuffer()
    if editor.multithreading:
        editor.awaitBufferFlushes()


@contextmanager
def placementSettings(editor: Editor, doBlockUpdates: bool = False) -> Iterator[None]:
    """Buffer placements with the given block-update setting, restoring everything afterwards.

    gdpc 8.1.0 bug: ``flushBuffer`` sends ``editor._bufferDoBlockUpdates``, which is set once
    in ``Editor.__init__`` and never follows ``editor.doBlockUpdates``. With buffering on,
    turning block updates off therefore has no effect and half of every bed/door breaks.
    The private attribute is patched too (looked up with getattr so a fixed gdpc still works).
    """
    oldBuffering = editor.buffering
    oldDoBlockUpdates = editor.doBlockUpdates
    oldBufferUpdates = getattr(editor, "_bufferDoBlockUpdates", None)

    editor.buffering = True
    _flushAndWait(editor)  # blocks the caller queued earlier go out with their own settings
    editor.doBlockUpdates = doBlockUpdates
    if oldBufferUpdates is not None:
        editor._bufferDoBlockUpdates = doBlockUpdates
    try:
        yield
    finally:
        _flushAndWait(editor)  # must finish sending before the settings change back
        if oldBufferUpdates is not None:
            editor._bufferDoBlockUpdates = oldBufferUpdates
        editor.doBlockUpdates = oldDoBlockUpdates
        editor.buffering = oldBuffering


MAX_FOUNDATION_DEPTH = 64  # deepest foundation column; deeper is an error (a building over a chasm)
_FOUNDATION_SINKS = frozenset({
    "minecraft:air", "minecraft:cave_air", "minecraft:void_air", "minecraft:water", "minecraft:lava",
    "minecraft:short_grass", "minecraft:tall_grass", "minecraft:fern", "minecraft:large_fern",
    "minecraft:seagrass", "minecraft:tall_seagrass", "minecraft:kelp", "minecraft:kelp_plant",
    "minecraft:snow", "minecraft:dead_bush", "minecraft:sweet_berry_bush", "minecraft:vine",
    "minecraft:sunflower", "minecraft:lilac", "minecraft:rose_bush", "minecraft:peony",
    "minecraft:pink_petals", "minecraft:wildflowers", "minecraft:leaf_litter", "minecraft:bush",
    "minecraft:firefly_bush", "minecraft:short_dry_grass", "minecraft:tall_dry_grass",
})


_BARE_GROUND = frozenset({"minecraft:dirt", "minecraft:coarse_dirt"})


def _isFoundationSink(blockId: str) -> bool:
    """Air, fluid or a plant: the foundation is built down through it."""
    return blockId in _FOUNDATION_SINKS or blockId.endswith(("_leaves", "_flower", "_sapling", "_tulip")) \
        or blockId in ("minecraft:dandelion", "minecraft:poppy", "minecraft:allium", "minecraft:azure_bluet",
                       "minecraft:oxeye_daisy", "minecraft:cornflower", "minecraft:lily_of_the_valley")


def fillFoundation(
    editor: Editor,
    box: Box,
    block: Block | str,
    worldSlice,
    surface: Block | str | None = None,
) -> int:
    """Fill every column under ``box`` from ``box.begin.y - 1`` down to solid ground.

    surface: the top block of each filled column (e.g. grass on a dirt foundation, so a porch
    or a corner the building does not cover reads as a bank of earth, not bare dirt); bare
    dirt right under the box (a slope the building was cut into) gets it too.
    None = ``block`` all the way up.
    ``worldSlice`` must have been loaded before the structure is placed. Returns the number
    of blocks placed.
    """
    if isinstance(block, str):
        block = Block(_namespaced(block))
    if isinstance(surface, str):
        surface = Block(_namespaced(surface))
    placed = 0
    for x in range(box.begin.x, box.end.x):
        for z in range(box.begin.z, box.end.z):
            # Down from under the floor through air, water and plants to solid ground: this
            # also fills the hollow under an overhang, which a heightmap does not see.
            y = box.begin.y - 1
            if surface is not None and worldSlice.getBlockGlobal(ivec3(x, y, z)).id in _BARE_GROUND:
                # A slope the building was cut into: its dirt is the surface now, so it gets grass.
                editor.placeBlockGlobal(ivec3(x, y, z), surface)
                placed += 1
                continue
            depth = 0
            while _isFoundationSink(worldSlice.getBlockGlobal(ivec3(x, y, z)).id):
                if depth >= MAX_FOUNDATION_DEPTH:
                    msg = f"no ground within {MAX_FOUNDATION_DEPTH} blocks under {(x, box.begin.y, z)}"
                    raise RuntimeError(msg)
                top = depth == 0 and surface is not None
                editor.placeBlockGlobal(ivec3(x, y, z), surface if top else block)
                placed += 1
                y -= 1
                depth += 1
    return placed


def groundLayersNBT(struct: nbt.NBTFile, paletteIndex: int = 0) -> int:
    """Number of bottom layers that are the structure's own ground (grass, dirt, ...).

    A layer counts when at least ``GROUND_LAYER_SHARE`` of its full area is ``GROUND_BLOCKS``;
    counting stops at the first layer that does not. These layers belong below the terrain
    surface; a structure starting with a floor (0) stands on top of the terrain.
    """
    size = getStructureSizeNBT(struct)
    perLayer = [0] * size.y
    for pos, name, _props, _entry in _iterRawBlocks(struct, paletteIndex):
        if name in GROUND_BLOCKS:
            perLayer[pos.y] += 1
    layers = 0
    for count in perLayer:
        if count < GROUND_LAYER_SHARE * size.x * size.z:
            break
        layers += 1
    return layers


_SIDES = frozenset(DIRECTIONS)


def _rotateSides(block: Block, rotation: int) -> Block:
    """Rotate the per-side states (fence / pane / wall / vine connections: ``north=true``...).

    gdpc rotates ``facing``, ``axis`` and ``rotation`` but leaves these alone, so without
    this a rotated fence would still connect towards its old neighbours.
    """
    if rotation % 4 == 0 or not _SIDES.intersection(block.states):
        return block
    states = {
        (DIRECTIONS[(DIRECTIONS.index(key) + rotation) % 4] if key in _SIDES else key): value
        for key, value in block.states.items()
    }
    return Block(block.id, states, block.data)


def placeBlocksNBT(
    editor: Editor,
    struct: nbt.NBTFile,
    transform: Transform,
    replace: Replacer | None = None,
    includeAir: bool = True,
    keep: bool = False,
    worldSlice=None,
    paletteIndex: int = 0,
    extraItems: ExtraItems | None = None,
    maxLayer: int | None = None,
) -> int:
    """Place the structure's blocks under ``transform``. Returns the number of blocks placed.

    maxLayer: only place layers up to this relative y (an unfinished building); None = all.

    ``keep=True`` behaves like ``/setblock ... keep`` and needs ``worldSlice`` (loaded before
    placement) to look up the existing blocks. ``extraItems`` adds items to containers.
    """
    if keep and worldSlice is None:
        msg = "keep=True requires a worldSlice loaded before placement"
        raise ValueError(msg)

    placed = 0
    with editor.pushTransform(transform):
        for pos, block in iterBlocksNBT(struct, paletteIndex, extraItems):
            if block.id == STRUCTURE_VOID or (maxLayer is not None and pos.y > maxLayer):
                continue
            if replace is not None:
                block = replace(block)
                if block is None:
                    continue
            if block.id in AIR_BLOCKS and (not includeAir or keep):
                continue
            if keep and worldSlice.getBlockGlobal(transform * pos).id not in AIR_BLOCKS:
                continue
            editor.placeBlock(pos, _rotateSides(block, transform.rotation))
            placed += 1
    return placed


def summonEntitiesNBT(
    editor: Editor, struct: nbt.NBTFile, transform: Transform, rotation: int,
) -> int:
    """Summon the structure's entities. Call only after the blocks have been sent."""
    count = 0
    for ent in iterEntitiesNBT(struct):
        editor.runCommandGlobal(entitySummonCommand(ent, transform, rotation))
        count += 1
    return count


# ---- Build --------------------------------------------------------------------------------

def buildFromNBT(
    editor: Editor,
    struct: nbt.NBTFile,
    position,
    rotation: int = 0,
    biome: str | None = None,
    replace: Replacer | dict[str, str] | None = None,
    foundation: Block | str | None = "minecraft:cobblestone",
    foundationSurface: Block | str | None = None,
    keep: bool = False,
    includeAir: bool = True,
    includeEntities: bool = True,
    doBlockUpdates: bool = False,
    paletteIndex: int = 0,
    facing: str | None = None,
    extraItems: ExtraItems | None = None,
    closeDoors: bool = True,
    maxLayer: int | None = None,
) -> Box:
    """Build ``struct`` with its minimum corner at ``position``; returns the occupied box.

    rotation: clockwise quarter turns (0-3).
    biome:    biome id, "auto" (read at the box centre) or None (no wood swap).
    facing:   one of DIRECTIONS; rotates the structure so its entrance (see
              ``findEntranceNBT``) points this way. Cannot be combined with ``rotation``.
    extraItems: items to add to containers, keyed by relative position (see ``ExtraItems``).
    closeDoors: place doors that were saved open as closed (``closeDoor``); trapdoors and
              fence gates are left as they are (open trapdoors are often shutters).
    maxLayer: build only up to this relative layer (an unfinished building, no entities).
    foundation: fills the terrain gap under the box (None = no foundation);
              ``foundationSurface`` is the top block of each filled column (see ``fillFoundation``).
    """
    if facing is not None:
        if rotation % 4 != 0:
            msg = "Pass either rotation or facing, not both"
            raise ValueError(msg)
        entrance = findEntranceNBT(struct, paletteIndex)
        if entrance is None:
            msg = f"facing={facing!r} requested, but the structure has no door or fence opening"
            raise ValueError(msg)
        rotation = rotationForFacing(entrance.direction, facing)

    rotation %= 4
    size = getStructureSizeNBT(struct)
    transform = _placementTransform(size, ivec3(*position), rotation)
    box = getStructureBox(size, transform)

    if biome == "auto":
        biome = editor.getBiomeGlobal(box.middle)
    replacer = makeReplacer(biome, replace)
    if closeDoors:
        replacer = closeDoor if replacer is None else chainReplacers(replacer, closeDoor)

    # The terrain must be read once, before anything is placed.
    worldSlice = editor.loadWorldSlice(box.toRect()) if (foundation is not None or keep) else None

    with placementSettings(editor, doBlockUpdates):
        if foundation is not None:
            baseBlock = Block(_namespaced(foundation)) if isinstance(foundation, str) else foundation
            swapped = replacer(baseBlock) if replacer is not None else None
            fillFoundation(
                editor, box, swapped if swapped is not None else baseBlock, worldSlice,
                surface=foundationSurface,
            )
        placeBlocksNBT(
            editor, struct, transform, replacer, includeAir, keep, worldSlice, paletteIndex,
            extraItems, maxLayer,
        )
        _flushAndWait(editor)  # walls must exist before item frames are summoned
        if includeEntities and maxLayer is None:
            summonEntitiesNBT(editor, struct, transform, rotation)
    return box


def buildNBT(editor: Editor, path: str | Path, position, rotation: int = 0, **kwargs) -> Box:
    """Load ``path`` and build it with ``buildFromNBT``."""
    return buildFromNBT(editor, loadStructureNBT(path), position, rotation, **kwargs)


# ---- Test ---------------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    structPath = sys.argv[1] if len(sys.argv) > 1 else "building/chalet1/chalet_1.nbt"
    struct = loadStructureNBT(structPath)
    size = getStructureSizeNBT(struct)
    entrance = findEntranceNBT(struct)
    print(f"{structPath}: size={tuple(size)}, entrance={entrance}")

    editor = Editor(buffering=True)
    editor.checkConnection()
    buildArea = editor.getBuildArea()
    terrain = editor.loadWorldSlice(buildArea.toRect())
    heightmap = terrain.heightmaps["MOTION_BLOCKING_NO_LEAVES"]

    # One copy per rotation in a 2x2 grid inside the build area.
    step = max(size.x, size.z) + 3
    for i, rotation in enumerate(range(4)):
        cornerX = buildArea.begin.x + (i % 2) * step
        cornerZ = buildArea.begin.z + (i // 2) * step
        footprint = heightmap[
            cornerX - buildArea.begin.x: cornerX - buildArea.begin.x + step - 3,
            cornerZ - buildArea.begin.z: cornerZ - buildArea.begin.z + step - 3,
        ]
        groundY = int(footprint.max())
        box = buildFromNBT(editor, struct, (cornerX, groundY, cornerZ), rotation=rotation, biome="auto")
        print(f"rotation {rotation}: {box.begin} .. {box.last}")

    centre = buildArea.middle
    editor.runCommandGlobal(f"tp @p {centre.x} {buildArea.end.y} {centre.z}")
    print("Done")
