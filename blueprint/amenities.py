"""Things a town needs besides houses: a well, street lanterns, fields, pastures, signs and
its chronicle.

* Well: in the middle of the plaza, with the town chronicle on a lectern in front of it.
* Lanterns: on posts beside the streets, every ``lampSpacing`` cells, alternating sides,
  and at the corners of the plaza, so the town is lit at night (mobs do not spawn there).
* Fields: fenced, hydrated crop fields outside the city wall (without a wall: in the farm
  belt, ``Blueprint.farmZone``), on dry ground that is level to within one block. A dirt
  track (one block wide, never a step of more than one block) leads from the road outside
  the nearest gate to each field's gate; a field no track can reach is not planted.
* Pastures: every third field is a fenced pasture instead, with grass, a hay bale, a water
  cauldron and a few animals (cows, sheep, pigs or chickens) that never despawn.
* Signs: welcome signs at the gates and shop signs beside the trades' doors (signs.py).

``planAmenities`` only decides where things go (pure data); ``buildAmenities`` places them.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

import numpy as np
import requests
from gdpc import Block, Editor
from gdpc.vector_tools import Rect, ivec2, ivec3

from nbt_builder import placementSettings, woodForBiome
from story import Book

from .blueprint import Blueprint, _dilate, _roadCostField, _tracePath, _windowSums
from .chronicle import townName, writeChronicle
from .households import writeHouseholdBooks
from .signs import Sign, buildSigns, planSigns
from .decor import Garden, buildGardens, buildScaffolding, markUnfinished, planGardens
from .walls import Wall, buildWall, planWall

__all__ = ["Amenities", "Field", "Lamp", "buildAmenities", "planAmenities"]

_CROPS = ("wheat", "carrots", "potatoes", "beetroots")
_CROP_MAX_AGE = {"wheat": 7, "carrots": 7, "potatoes": 7, "beetroots": 3}
_FIELD = 11  # 9 x 9 farmland with a water spring in the middle, plus a ring of fence
_ANIMALS = {"cow": 3, "sheep": 4, "pig": 3, "chicken": 5}  # animal -> how many per pasture
_PASTURE_EVERY = 3  # every third field is a pasture
_FARM_REACH = 60    # fields lie at most this far outside the wall


@dataclass(frozen=True)
class Lamp:
    position: ivec3  # ground cell (first free y) of the post


@dataclass(frozen=True)
class Field:
    rect: Rect       # world XZ, fence ring included
    crop: str
    gate: str        # side of the fence ring with the gate (faces the town)
    animal: str | None = None  # set: a pasture for these animals instead of a crop field


@dataclass
class Amenities:
    wood: str
    well: Rect                     # 3 x 3, world XZ
    lectern: ivec3
    lecternFacing: str
    chronicle: Book
    lamps: list[Lamp] = field(default_factory=list)
    fields: list[Field] = field(default_factory=list)
    wall: Wall | None = None
    gardens: list[Garden] = field(default_factory=list)
    unfinished: int | None = None  # index of the house still being built
    signs: list[Sign] = field(default_factory=list)
    townName: str = ""
    tracks: set[tuple[int, int]] = field(default_factory=set)  # world XZ of the dirt tracks to the fields


def planAmenities(
    blueprint: Blueprint,
    seed: int | None = None,
    water: np.ndarray | None = None,
    lampSpacing: int = 10,
    fieldsPerHouse: float = 0.25,
    maxFields: int = 80,
    walls: bool = True,
    unfinishedHouse: bool = True,
) -> Amenities:
    """Decide where the well, lanterns and fields go and write the chronicle.

    water: True where the surface is water, indexed like ``blueprint.heightmap``.
    fieldsPerHouse: fields planted per house (at least 2), up to ``maxFields``.
    walls:        put a city wall with gates around the town (see walls.py); the fields
                  lie outside it.
    unfinishedHouse: leave the house farthest from the plaza half built (see decor.py).
    Gardens are planted on the unused grass inside the town.
    """
    if not blueprint.squares or blueprint.townBounds is None:
        msg = "planAmenities needs a town blueprint from planTown (plaza and town bounds)"
        raise ValueError(msg)
    rng = random.Random(seed)
    area = blueprint.area
    ox, oz = area.offset.x, area.offset.y
    heights = np.asarray(blueprint.heightmap)
    sizeX, sizeZ = heights.shape
    wet = np.zeros(heights.shape, dtype=bool) if water is None else np.asarray(water, dtype=bool)

    # Everything already taken: footprints, roads and the plaza.
    taken = wet.copy()
    for p in blueprint.placements:
        fp = p.footprint
        taken[fp.offset.x - ox:fp.offset.x - ox + fp.size.x, fp.offset.y - oz:fp.offset.y - oz + fp.size.y] = True
    road = np.zeros(heights.shape, dtype=bool)
    for x, z in blueprint.roadCells():
        road[x - ox, z - oz] = True
    taken |= road

    plaza = blueprint.squares[0]
    pcx = plaza.offset.x + plaza.size.x // 2
    pcz = plaza.offset.y + plaza.size.y // 2
    biomes = [p.biome for p in blueprint.placements if p.biome]
    wood = woodForBiome(max(set(biomes), key=biomes.count), default="oak") if biomes else "oak"
    well = Rect(ivec2(pcx - 1, pcz - 1), ivec2(3, 3))

    # ---- Lanterns ----------------------------------------------------------------------------
    lamps: list[Lamp] = []
    lampAt = np.zeros(heights.shape, dtype=bool)

    def tryLamp(x: int, z: int, nearRoad: tuple[int, int]) -> bool:
        lx, lz = x - ox, z - oz
        if not (0 <= lx < sizeX and 0 <= lz < sizeZ) or taken[lx, lz]:
            return False
        if lampAt[max(0, lx - 4):lx + 5, max(0, lz - 4):lz + 5].any():
            return False
        rx, rz = nearRoad[0] - ox, nearRoad[1] - oz
        if abs(int(heights[lx, lz]) - int(heights[rx, rz])) > 1:
            return False
        lampAt[lx, lz] = True
        taken[lx, lz] = True
        lamps.append(Lamp(ivec3(x, int(heights[lx, lz]), z)))
        return True

    # Plaza corners, just outside the square.
    for x, z in (
        (plaza.offset.x - 1, plaza.offset.y - 1),
        (plaza.offset.x + plaza.size.x, plaza.offset.y - 1),
        (plaza.offset.x - 1, plaza.offset.y + plaza.size.y),
        (plaza.offset.x + plaza.size.x, plaza.offset.y + plaza.size.y),
    ):
        tryLamp(x, z, (min(max(x, plaza.offset.x), plaza.offset.x + plaza.size.x - 1),
                       min(max(z, plaza.offset.y), plaza.offset.y + plaza.size.y - 1)))
    # Along every street: beside the road band, alternating sides.
    width = blueprint.roadWidth
    low, high = -((width - 1) // 2) - 1, width - (width - 1) // 2
    for road_ in blueprint.roads:
        cells = list(road_.cells())
        if len(cells) < 2:
            continue
        horizontal = cells[0].y == cells[-1].y
        for i in range(lampSpacing // 2, len(cells), lampSpacing):
            c = cells[i]
            sides = (high, low) if (i // lampSpacing) % 2 else (low, high)
            for side in sides:
                x, z = (c.x, c.y + side) if horizontal else (c.x + side, c.y)
                if tryLamp(x, z, (c.x, c.y)):
                    break

    # ---- Wall around the houses and streets; the fields go outside it ----------------------
    town = blueprint.townBounds
    used = taken.copy() & ~wet
    pureWater = wet if blueprint.water is None else np.asarray(blueprint.water, dtype=bool)
    wallPlan = planWall(blueprint, used, pureWater, seed) if walls else None
    if wallPlan is not None and not wallPlan.gates:
        # No way out through it: a closed wall would shut the fields off. Leave it out
        # (planWall only adds gate roads for the gates it made, so there is nothing to undo).
        wallPlan = None
    road = np.zeros(heights.shape, dtype=bool)  # gate roads were added: read them again
    for x, z in blueprint.roadCells():
        road[x - ox, z - oz] = True

    # ---- Fields and pastures, with dirt tracks to the roads ---------------------------------
    if wallPlan is not None:
        # Anywhere outside the wall, a little away from it.
        enclosed = _dilate(wallPlan.inside, 2 * 3 + 1)
        allowed = ~enclosed
    else:
        # No wall: in the farm belt around the town.
        zone = blueprint.farmZone
        allowed = np.zeros(heights.shape, dtype=bool)
        zx0, zz0 = max(0, zone.offset.x - ox), max(0, zone.offset.y - oz)
        zx1, zz1 = min(sizeX, zone.offset.x - ox + zone.size.x), min(sizeZ, zone.offset.y - oz + zone.size.y)
        allowed[zx0:zx1, zz0:zz1] = True
        allowed[town.offset.x - ox - 2:town.offset.x - ox + town.size.x + 2,
                town.offset.y - oz - 2:town.offset.y - oz + town.size.y + 2] = False
    allowed[[0, -1], :] = False
    allowed[:, [0, -1]] = False
    bad = ~allowed | taken | road
    if wallPlan is not None:
        for tx, tz in wallPlan.towers:
            bad[max(0, tx - ox - 3):tx - ox + 4, max(0, tz - oz - 3):tz - oz + 4] = True
    # Keep the gate roads free to carry on into the country: lanes along the main directions.
    lane = blueprint.roadWidth // 2 + 3
    bad[max(0, pcx - ox - lane):pcx - ox + lane + 1, :] = True
    bad[:, max(0, pcz - oz - lane):pcz - oz + lane + 1] = True
    F = _FIELD
    houses = sum(p.typeName == "chalet" for p in blueprint.placements)
    wanted = int(min(maxFields, max(2, round(fieldsPerHouse * houses))))

    # Tracks start from the roads outside the wall (the gate roads' stretch into the country;
    # without a wall, every street) and cross open ground, never a step of more than one block.
    sources = road & ~wallPlan.inside if wallPlan is not None else road.copy()
    obstacle = wet | taken & ~road
    if wallPlan is not None:
        obstacle |= wallPlan.inside & ~road
        for tx, tz in wallPlan.towers:
            obstacle[max(0, tx - ox - 2):tx - ox + 3, max(0, tz - oz - 2):tz - oz + 3] = True
    # Farmland stays within _FARM_REACH of the wall (or the town), which also keeps the
    # searches small on a large map.
    core = wallPlan.inside if wallPlan is not None else _dilate(road, 3)
    obstacle |= ~_dilate(core, 2 * _FARM_REACH + 1)
    obstacle[[0, -1], :] = True
    obstacle[:, [0, -1]] = True

    def trackCost(extra: np.ndarray | None = None):
        blockedCells = obstacle if extra is None else obstacle | extra
        cost3, pred = _roadCostField(blockedCells & ~sources, sources, heights, 0.5, 1.5, maxStep=1)
        return cost3, pred

    # First the walking distance from the gates to every cell: fields are chosen along the
    # ways out of town, where people would really farm, and every one of them can be reached.
    cost3, _ = trackCost()
    walk = cost3.min(axis=2)
    spots: list[tuple[int, int]] = []  # local min corners of the chosen fields
    if sizeX >= F and sizeZ >= F:
        hf = heights.astype(np.float64)
        n = F * F
        mean = _windowSums(hf, F, F) / n
        spread = np.sqrt(np.maximum(_windowSums(hf * hf, F, F) / n - mean * mean, 0.0))
        centre = walk[F // 2:F // 2 + mean.shape[0], F // 2:F // 2 + mean.shape[1]]
        score = centre + 4.0 * spread  # inf where no track can get there
        while len(spots) < wanted:
            blocked = _windowSums(bad.astype(np.float64), F, F) > 0
            sc = np.where(blocked, np.inf, score)
            i = int(np.argmin(sc))
            if not np.isfinite(sc.flat[i]):
                break
            fx, fz = (int(v) for v in np.unravel_index(i, sc.shape))
            patch = heights[fx:fx + F, fz:fz + F]
            if int(patch.max()) - int(patch.min()) > 1:
                score[fx, fz] = np.inf  # not level enough: try the next spot
                continue
            spots.append((fx, fz))
            bad[max(0, fx - 2):fx + F + 2, max(0, fz - 2):fz + F + 2] = True  # a lane between fields

    # Then the tracks themselves, around the fields: each field takes the gate side that is
    # cheapest to reach and follows the search back to the road.
    fieldMask = np.zeros(heights.shape, dtype=bool)
    for fx, fz in spots:
        fieldMask[fx:fx + F, fz:fz + F] = True
    cost3, pred = trackCost(fieldMask)
    cost = cost3.min(axis=2)
    fields: list[Field] = []
    tracks: set[tuple[int, int]] = set()
    for fx, fz in spots:
        best = None
        for side, (gx_, gz_), (ux, uz) in (
            ("north", (fx + F // 2, fz), (0, -1)), ("south", (fx + F // 2, fz + F - 1), (0, 1)),
            ("west", (fx, fz + F // 2), (-1, 0)), ("east", (fx + F - 1, fz + F // 2), (1, 0)),
        ):
            sx, sz = gx_ + ux, gz_ + uz  # just outside the gate
            if 0 <= sx < sizeX and 0 <= sz < sizeZ and np.isfinite(cost[sx, sz]) \
                    and abs(int(heights[sx, sz]) - int(heights[gx_, gz_])) <= 1:
                if best is None or cost[sx, sz] < best[0]:
                    best = (float(cost[sx, sz]), side, sx, sz)
        if best is None:
            continue  # nothing leads there: no field that nobody can reach
        _, side, sx, sz = best
        for x, z in _tracePath(pred, sx, sz, int(cost3[sx, sz].argmin())):
            if not sources[x, z]:
                tracks.add((ox + x, oz + z))
        crop = rng.choice(_CROPS)
        animal = rng.choice(sorted(_ANIMALS)) if len(fields) % _PASTURE_EVERY == _PASTURE_EVERY - 1 else None
        fields.append(Field(Rect(ivec2(ox + fx, oz + fz), ivec2(F, F)), crop, side, animal))
    for f in fields:
        r = f.rect
        used[r.offset.x - ox:r.offset.x - ox + r.size.x, r.offset.y - oz:r.offset.y - oz + r.size.y] = True
    for x, z in tracks:
        used[x - ox, z - oz] = True

    road = np.zeros(heights.shape, dtype=bool)  # gate roads were added: read them again
    for x, z in blueprint.roadCells():
        road[x - ox, z - oz] = True
    inTown = np.zeros(heights.shape, dtype=bool)
    inTown[town.offset.x - ox:town.offset.x - ox + town.size.x, town.offset.y - oz:town.offset.y - oz + town.size.y] = True
    free = inTown & ~used & ~road & ~wet & ~_dilate(lampAt, 3)
    free[pcx - ox - 2:pcx - ox + 3, pcz - oz - 1:pcz - oz + 4] = False  # around the well and lectern
    gardens = planGardens(blueprint, free, seed)
    unfinished = markUnfinished(blueprint) if unfinishedHouse else None

    name = townName(rng)
    residents = writeHouseholdBooks(blueprint, seed, name, fields, lamps=len(lamps), walled=wallPlan is not None)
    signTaken = used | road | wet | _dilate(lampAt, 1)
    signs = planSigns(
        blueprint, wallPlan, name, signTaken, wood, seed,
        lamps={(lamp.position.x, lamp.position.z) for lamp in lamps},
    )
    chronicle = writeChronicle(
        blueprint, seed,
        [(f.crop, (f.rect.offset.x + F // 2, f.rect.offset.y + F // 2)) for f in fields if f.animal is None],
        name=name,
        keepers=residents,
        pastures=[(f.animal, (f.rect.offset.x + F // 2, f.rect.offset.y + F // 2)) for f in fields if f.animal],
        gates=len(wallPlan.gates) if wallPlan is not None else 0,
        towers=len(wallPlan.towers) if wallPlan is not None else 0,
        unfinished=blueprint.placements[unfinished] if unfinished is not None else None,
    )
    return Amenities(
        wood=wood, well=well, lectern=ivec3(pcx, int(heights[pcx - ox, pcz + 2 - oz]), pcz + 2),
        lecternFacing="south", chronicle=chronicle, lamps=lamps, fields=fields,
        wall=wallPlan, gardens=gardens, unfinished=unfinished, signs=signs, townName=name,
        tracks=tracks,
    )


def buildAmenities(editor: Editor, blueprint: Blueprint, amenities: Amenities, worldSlice=None) -> None:
    """Place the well, lectern, lanterns, fields, pastures (with their animals), signs, wall,
    gardens and scaffolding (after
    ``buildBlueprint``). ``worldSlice`` (read before building) tells where the soil is for
    gardens; without it no gardens are planted."""
    if amenities.wall is not None:
        buildWall(editor, blueprint, amenities.wall, worldSlice=worldSlice)
    if amenities.unfinished is not None:
        buildScaffolding(editor, blueprint, amenities.unfinished)
    if worldSlice is not None:
        buildGardens(editor, blueprint, amenities.gardens, worldSlice)
    ox, oz = blueprint.area.offset.x, blueprint.area.offset.y
    heights = np.asarray(blueprint.heightmap)
    air = Block("minecraft:air")
    fence = Block(f"minecraft:{amenities.wood}_fence")
    rng = random.Random(len(amenities.lamps) * 7919 + len(amenities.fields))
    animals: list[dict] = []

    def g(x: int, z: int) -> int:
        return int(heights[x - ox, z - oz])

    with placementSettings(editor):
        # Well: stone-brick rim, a spring in the middle, posts and a slab roof.
        w = amenities.well
        y = max(g(x, z) for x in range(w.offset.x, w.offset.x + 3) for z in range(w.offset.y, w.offset.y + 3))
        for x in range(w.offset.x, w.offset.x + 3):
            for z in range(w.offset.y, w.offset.y + 3):
                centre = (x - w.offset.x, z - w.offset.y) == (1, 1)
                for yy in range(g(x, z) - 1, y):  # level the ground under the rim
                    editor.placeBlockGlobal(ivec3(x, yy, z), Block("minecraft:stone_bricks"))
                if centre:
                    editor.placeBlockGlobal(ivec3(x, y - 2, z), Block("minecraft:stone_bricks"))
                    editor.placeBlockGlobal(ivec3(x, y - 1, z), Block("minecraft:water"))
                    editor.placeBlockGlobal(ivec3(x, y, z), air)
                    editor.placeBlockGlobal(ivec3(x, y + 1, z), air)
                    editor.placeBlockGlobal(ivec3(x, y + 2, z), Block("minecraft:iron_chain"))
                else:
                    corner = (x - w.offset.x) in (0, 2) and (z - w.offset.y) in (0, 2)
                    editor.placeBlockGlobal(ivec3(x, y, z), Block("minecraft:stone_brick_wall" if corner else "minecraft:stone_brick_slab"))
                    editor.placeBlockGlobal(ivec3(x, y + 1, z), fence if corner else air)
                    editor.placeBlockGlobal(ivec3(x, y + 2, z), fence if corner else air)
                editor.placeBlockGlobal(ivec3(x, y + 3, z), Block(f"minecraft:{amenities.wood}_slab"))
        # The chronicle on a lectern in front of the well.
        book = amenities.chronicle
        lp = amenities.lectern
        editor.placeBlockGlobal(lp, Block(
            "minecraft:lectern", {"facing": amenities.lecternFacing, "has_book": "true"},
            data=f"{{Book:{book.itemSNBT()},Page:0}}",
        ))
        editor.placeBlockGlobal(lp + ivec3(0, 1, 0), air)

        # Lanterns on posts.
        for lamp in amenities.lamps:
            p = lamp.position
            editor.placeBlockGlobal(p, fence)
            editor.placeBlockGlobal(p + ivec3(0, 1, 0), fence)
            editor.placeBlockGlobal(p + ivec3(0, 2, 0), Block("minecraft:lantern"))

        # Fields.
        for f in amenities.fields:
            r = f.rect
            gateX = r.offset.x + r.size.x // 2
            gateZ = r.offset.y + r.size.y // 2
            gatePos = {
                "north": (gateX, r.offset.y), "south": (gateX, r.offset.y + r.size.y - 1),
                "west": (r.offset.x, gateZ), "east": (r.offset.x + r.size.x - 1, gateZ),
            }[f.gate]
            x0, z0 = r.offset.x, r.offset.y
            x1, z1 = x0 + r.size.x - 1, z0 + r.size.y - 1
            ring = {(x, z) for x in range(x0, x1 + 1) for z in range(z0, z1 + 1) if x in (x0, x1) or z in (z0, z1)}
            grazing: list[tuple[int, int, int]] = []
            # One level for the whole field, the gate's (so its track still meets it): on a
            # slope the spring would otherwise run down onto the lower rows, and a fence that
            # steps leaves a gap. Lower cells are filled with dirt, higher ones cut down.
            y = g(*gatePos)
            for x in range(x0, x1 + 1):
                for z in range(z0, z1 + 1):
                    ground = g(x, z)
                    for fy in range(ground - 1, y - 1):
                        editor.placeBlockGlobal(ivec3(x, fy, z), Block("minecraft:dirt"))
                    for fy in range(y, ground + 2):
                        editor.placeBlockGlobal(ivec3(x, fy, z), air)
                    if ground != y:
                        editor.placeBlockGlobal(ivec3(x, y - 1, z), Block("minecraft:grass_block"))
                    editor.placeBlockGlobal(ivec3(x, y + 1, z), air)
                    if (x, z) in ring:
                        if (x, z) == gatePos:
                            editor.placeBlockGlobal(ivec3(x, y, z), Block(
                                f"minecraft:{amenities.wood}_fence_gate", {"facing": f.gate, "open": "false"},
                            ))
                        else:
                            # Block updates are off, so the fence's connections are set here.
                            sides = {
                                side: str((x + dx, z + dz) in ring).lower()
                                for side, (dx, dz) in (("north", (0, -1)), ("south", (0, 1)), ("west", (-1, 0)), ("east", (1, 0)))
                            }
                            editor.placeBlockGlobal(ivec3(x, y, z), Block(fence.id, sides))
                    elif f.animal is not None:
                        # Pasture: grass, a water trough in the middle and a hay bale beside it.
                        editor.placeBlockGlobal(ivec3(x, y - 1, z), Block("minecraft:grass_block"))
                        if (x, z) == (gateX, gateZ):
                            editor.placeBlockGlobal(ivec3(x, y, z), Block("minecraft:water_cauldron", {"level": "3"}))
                        elif (x, z) == (gateX + 1, gateZ):
                            editor.placeBlockGlobal(ivec3(x, y, z), Block("minecraft:hay_block"))
                        else:
                            grazing.append((x, y, z))
                    elif (x, z) == (gateX, gateZ):
                        editor.placeBlockGlobal(ivec3(x, y - 1, z), Block("minecraft:water"))
                        editor.placeBlockGlobal(ivec3(x, y, z), Block(f"minecraft:{amenities.wood}_trapdoor", {"half": "top"}))
                    else:
                        editor.placeBlockGlobal(ivec3(x, y - 1, z), Block("minecraft:farmland", {"moisture": "7"}))
                        age = rng.randint(_CROP_MAX_AGE[f.crop] // 2, _CROP_MAX_AGE[f.crop])
                        editor.placeBlockGlobal(ivec3(x, y, z), Block(f"minecraft:{f.crop}", {"age": str(age)}))
            if f.animal is not None:
                for x, y, z in rng.sample(grazing, k=min(len(grazing), _ANIMALS[f.animal])):
                    animals.append({
                        "id": f"minecraft:{f.animal}", "x": x, "y": y, "z": z,
                        "data": "{PersistenceRequired:1b}",
                    })

        # Dirt tracks out to the fields.
        for x, z in amenities.tracks:
            y = g(x, z)
            editor.placeBlockGlobal(ivec3(x, y - 1, z), Block("minecraft:dirt_path"))
            editor.placeBlockGlobal(ivec3(x, y, z), air)
            editor.placeBlockGlobal(ivec3(x, y + 1, z), air)

        buildSigns(editor, amenities.signs)

    if animals:
        # One request for every animal. GDMC-HTTP spawns them in unloaded chunks too; they are
        # saved with the chunk. Spawned after the blocks so they stand on the finished ground.
        editor.flushBuffer()
        response = requests.put(f"{editor.host}/entities", json=animals, timeout=60)
        response.raise_for_status()
        failed = [r for r in response.json() if r.get("status") != 1]
        if failed:
            msg = f"spawning {len(failed)} of {len(animals)} animals failed: {failed[:3]}"
            raise RuntimeError(msg)
