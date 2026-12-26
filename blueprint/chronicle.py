"""The town chronicle: a written book that tells how this particular town grew.

Every sentence is built from facts of the plan (where each building stands relative to the
plaza, the land, water, farms, which houses were rebuilt, how far the town reaches), so the
story fits the settlement it is placed in. Wording is varied with a seeded random generator;
no language model is used, so the same plan and seed always give the same book.
"""

from __future__ import annotations

import math
import random
from collections import Counter
from pathlib import Path

import numpy as np
from gdpc.vector_tools import ivec3

from story.story import NAMES_FILE, Book, _paginate, loadNames

from .blueprint import Blueprint

__all__ = ["townName", "writeChronicle"]

_PREFIXES = (
    "Ash", "Bram", "Wil", "Thorn", "Elm", "Brook", "Stone", "Fern", "Haw", "Red", "Gold",
    "Marsh", "Wynd", "Cold", "Hollin", "Lark", "Fox", "Alder", "Kettle", "Rook",
)
_SUFFIXES = (
    "ford", "wick", "stead", "ham", "by", "dale", "mere", "hollow", "field", "worth", "ton",
    "gate", "combe", "bury",
)
_TRADES = {
    "church": ("the church", "prayed", "the priest"),
    "bakery": ("the bakery", "baked bread for the whole street", "the baker"),
    "smith": ("the smithy", "shod horses and mended tools", "the smith"),
    "lumber": ("the lumber yard", "cut timber for every new roof", "the woodcutter"),
    "chalet": ("a house", "lived", "a family"),
}
_SINGULARS = {"church": "church", "bakery": "bakery", "smith": "smithy", "lumber": "lumber yard"}
_PLURALS = {"church": "churches", "bakery": "bakeries", "smith": "smithies", "lumber": "lumber yards"}
_NUMBERS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten"}
_COMPASS = ("east", "south-east", "south", "south-west", "west", "north-west", "north", "north-east")
_CROPS = {"wheat": "wheat", "carrots": "carrots", "potatoes": "potatoes", "beetroots": "beetroot"}
_ANIMAL_WORDS = {"cow": "cows", "sheep": "sheep", "pig": "pigs", "chicken": "chickens"}
# One-liners about each trade. Kaomoji only (no emoji): the game font draws these.
_QUIPS = {
    "church": ("The bell is loud. Very loud. (o_O)", "Sermons are short, thank goodness. (-人-)"),
    "bakery": ("The whole street smells of bread at dawn. (*´▽`*)", "Nobody mentions the burnt batch of last spring. (^_^;)"),
    "smith": ("Bring your broken tools, not your broken heart. (•_•)", "The hammering starts at sunrise. Sorry! (>_<)"),
    "lumber": ("Mind the falling logs! (ﾟДﾟ;)", "Not a single tree is safe. (¬_¬)"),
}


def _listing(words: list[str]) -> str:
    """"a", "a and b", "a, b and c"."""
    return words[0] if len(words) == 1 else ", ".join(words[:-1]) + " and " + words[-1]


def townName(rng: random.Random) -> str:
    """A made-up English place name such as "Brookwick"."""
    return rng.choice(_PREFIXES) + rng.choice(_SUFFIXES)


def _direction(dx: float, dz: float) -> str:
    """Compass word for a world offset (x east, z south)."""
    angle = math.atan2(dz, dx)
    return _COMPASS[round(angle / (math.pi / 4)) % 8]


def _pretty(biome: str | None) -> str:
    if not biome:
        return "open land"
    return biome.split(":")[-1].replace("_", " ")


def writeChronicle(
    blueprint: Blueprint,
    seed: int | None,
    farms: list[tuple[str, tuple[int, int]]],
    names: list[str] | None = None,
    gates: int = 0,
    towers: int = 0,
    unfinished=None,
    name: str | None = None,
    pastures: list[tuple[str, tuple[int, int]]] | None = None,
    keepers: dict[int, str] | None = None,
) -> Book:
    """Write the chronicle of ``blueprint``.

    farms: ``(crop, world centre (x, z))`` of every field planted around the town.
    names: resident names; None = ``building/names.txt``.
    gates, towers: of the city wall (0 = no wall).
    unfinished: the ``Placement`` of the house still being built, or None.
    name: the town's name; None = made up here.
    pastures: ``(animal, world centre (x, z))`` of every fenced pasture.
    keepers: placement index -> name of who lives or works there, so the chronicle
             names the same baker as the baker's own ledger; None = names drawn here.

    The tone is light (the residents joke about each other, a kaomoji here and there), but
    every place, trade, number and direction mentioned really is in the settlement.
    """
    rng = random.Random(seed)
    if names is None:
        names = loadNames(Path(__file__).resolve().parent.parent / "building" / NAMES_FILE)
    people = rng.sample(names, k=min(len(names), 6))
    if name is None:
        name = townName(rng)
    plaza = blueprint.squares[0]
    cx = plaza.offset.x + plaza.size.x / 2.0
    cz = plaza.offset.y + plaza.size.y / 2.0
    year = rng.randrange(310, 880)

    def where(p) -> tuple[str, int]:
        mx = p.footprint.offset.x + p.footprint.size.x / 2.0
        mz = p.footprint.offset.y + p.footprint.size.y / 2.0
        return _direction(mx - cx, mz - cz), int(round(math.hypot(mx - cx, mz - cz)))

    placements = blueprint.placements
    houses = [p for p in placements if p.typeName == "chalet"]
    trades = [p for p in placements if p.typeName != "chalet"]
    keepers = keepers or {}
    indexOf = {id(p): i for i, p in enumerate(placements)}
    biomes = Counter(p.biome for p in placements if p.biome)
    biome = _pretty(biomes.most_common(1)[0][0] if biomes else None)
    ground = np.asarray(blueprint.heightmap)
    relief = int(ground.max() - ground.min())
    town = blueprint.townBounds

    paragraphs: list[str] = []
    paragraphs.append(rng.choice((
        f"This is the chronicle of {name}. It lives on this lectern by the well, so please "
        f"do not take it home (^_^;)",
        f"Hello, traveller! (^o^)/ This book tells how {name} came to be. Mind the pages, "
        f"some of them are older than the baker.",
    )))
    founder, second = people[0], people[1 % len(people)]
    land = rng.choice(("hilly", "bumpy", "rolling")) if relief > 8 else rng.choice(("flat", "level", "wide open"))
    paragraphs.append(
        f"In the year {year}, {founder} and {second} wandered into the {land} {biome}, "
        f"argued for three days about where to dig, and finally picked the driest, flattest "
        f"spot for a well. (-_-) zzZ"
    )
    paragraphs.append(
        "Around the well they paved a square, and from its sides they laid the first "
        "streets. Nobody remembers who won the argument. Both of them still say it was them."
    )
    if trades:
        first = trades[0]
        what = _TRADES.get(first.typeName, (f"the {first.typeName}", "worked", "its keeper"))[0]
        paragraphs.append(
            f"The first building they raised was {what}, right beside the square, so that "
            f"everyone coming for water had to walk past its door. Clever! (¬‿¬)"
        )
    # The first of each trade gets its own story; the ones opened later share a paragraph.
    seenTrades = {trades[0].typeName} if trades else set()
    firsts, more = [], Counter()
    for p in trades[1:]:
        if p.typeName in seenTrades:
            more[p.typeName] += 1
        else:
            seenTrades.add(p.typeName)
            firsts.append(p)
    later = year
    for i, p in enumerate(firsts, start=1):
        what, deed, keeper = _TRADES.get(p.typeName, (f"the {p.typeName}", "worked", "its keeper"))
        direction, distance = where(p)
        later += rng.randrange(3, 9)  # each one some years after the one before
        person = keepers.get(indexOf[id(p)], people[(i + 1) % len(people)])
        quip = _QUIPS.get(p.typeName)
        paragraphs.append(rng.choice((
            f"By {later}, {what} stood {distance} steps {direction} of the well. {person}, "
            f"{keeper}, {deed} there." + (f" {rng.choice(quip)}" if quip else ""),
            f"In {later} {person} opened {what} to the {direction}, about {distance} steps "
            f"from the square, and {deed}." + (f" {rng.choice(quip)}" if quip else ""),
        )))
    if more:
        listed = _listing([
            f"{_NUMBERS.get(n, str(n))} more {_PLURALS.get(t, t + 's') if n > 1 else _SINGULARS.get(t, t)}"
            for t, n in more.most_common()
        ])
        paragraphs.append(rng.choice((
            f"Business was good, so {listed} opened along the newer streets. Competition is "
            f"healthy, they say. They also say a lot of other things about each other. (¬_¬)",
            f"As the town grew, so did the work: {listed} followed. Ask any of them who is the "
            f"best, and you will hear a very long answer. (^_^;)",
        )))
    if houses:
        far = max(where(p)[1] for p in houses)
        rebuilt = sum(p.level > 0 for p in houses)
        span = rng.randrange(40, 120)
        paragraphs.append(
            f"Over the next {span} years the town grew street by street. Today {len(houses)} "
            f"families live in {name}. The oldest houses face the square; the newest stand "
            f"{far} steps out, where the streets give up. (｀・ω・´)"
        )
        if rebuilt:
            paragraphs.append(
                f"{rebuilt} of those families did well enough to pull down their first cottage "
                f"and build a bigger home on the same plot. Their neighbours are only a "
                f"little jealous. (￣ヘ￣)"
            )
    if farms:
        crops = Counter(crop for crop, _ in farms)
        listed = _listing([_CROPS.get(c, c) for c, _ in crops.most_common()])
        sides = Counter(_direction(x - cx, z - cz) for _, (x, z) in farms)
        side = sides.most_common(1)[0][0]
        paragraphs.append(
            (f"Outside the wall, dirt tracks lead from the gates to {len(farms)} fenced fields of "
             if gates else f"Beyond the last houses lie {len(farms)} fenced fields of ")
            + f"{listed}, most of them to the {side}. Each one has a little spring in its "
            f"middle, so nobody has to carry buckets. (^▽^)"
        )
    if pastures:
        animals = Counter(animal for animal, _ in pastures)
        listed = _listing([_ANIMAL_WORDS.get(a, a) for a, _ in animals.most_common()])
        paragraphs.append(
            f"Between the fields, {len(pastures)} pasture{'s' if len(pastures) > 1 else ''} "
            f"keep {listed}, with hay and a water trough. Please close the gate behind you, "
            f"or you will be chasing them until supper. (>_<)"
        )
    if gates:
        paragraphs.append(
            f"When raiders were seen on the road, the people of {name} built a wall around "
            f"the houses, following every bump of the land, with "
            f"{gates} gate{'s' if gates > 1 else ''}"
            + (f" and {towers} watchtowers" if towers else "")
            + f". {'Ladders by the gates lead' if gates > 1 else 'A ladder by the gate leads'} up to "
            "the walkway. The view is lovely. (・ω・)ノ"
        )
    elif town is not None:
        paragraphs.append(
            f"The town now spans {town.size.x} by {town.size.y} steps. A ring of open land "
            f"is left around the fields, in case someone ever feels like building a wall."
        )
    if unfinished is not None:
        direction, distance = where(unfinished)
        builder = keepers.get(indexOf[id(unfinished)], people[-1])
        paragraphs.append(
            f"The newest house, {distance} steps {direction} of the well, is not finished yet. "
            f"{builder} says it will be done before winter. {builder.split()[0]} said that last winter "
            f"too. (^_^;)"
        )
    paragraphs.append(rng.choice((
        f"Whoever reads this: draw some water, light the lanterns at dusk, and add your "
        f"own page to the story of {name}. (^_^)/~",
        f"May the lanterns of {name} never go out, and may the bread never burn. \\(^o^)/",
    )))
    pages = _paginate([line for paragraph in paragraphs for line in (paragraph, "")], Path(name), name)
    title = f"Chronicle of {name}"
    return Book(title=title, author=people[0], pages=pages, chestPos=ivec3(0, 0, 0))
