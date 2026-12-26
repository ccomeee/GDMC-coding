"""Household books: a diary in every house and a ledger in every trade without a story.

Buildings whose folder has a ``story.md`` keep that story (story/). Every other building gets
a short book written from facts of the plan: where it stands from the well, whether the
family rebuilt their home, the nearest trade, the nearest field or pasture, the family next
door. The tone is light, with kaomoji (no emoji), but nothing is mentioned that is not there.

The book goes into a new chest just inside the door, beside the way in
(``blueprint.doorChestSpot``). A building with no room there gets no book.
"""

from __future__ import annotations

import math
import random
from dataclasses import replace
from pathlib import Path

from story.story import NAMES_FILE, Book, _paginate, loadNames

from .blueprint import Blueprint, Placement, doorChestSpot

__all__ = ["writeHouseholdBooks"]

_SURNAMES = (
    "Miller", "Thatcher", "Cooper", "Fletcher", "Barley", "Hayward", "Brook", "Mason", "Carter",
    "Fisher", "Wheeler", "Turner", "Baxter", "Holt", "Marsh", "Hedge", "Penny", "Ashby",
    "Croft", "Dale", "Fairweather", "Goodwin", "Hollis", "Kettle", "Lark", "Meadows", "Nettle",
    "Oakes", "Pickett", "Quill", "Rowe", "Sparrow", "Tanner", "Underhill", "Vane", "Webb",
    "Yarrow", "Bellamy", "Clover", "Dunn", "Ember", "Frost", "Gale", "Honey", "Ivy", "Juniper",
)
_COMPASS = ("east", "south-east", "south", "south-west", "west", "north-west", "north", "north-east")
_TRADE_WORDS = {"church": "the church", "bakery": "the bakery", "smith": "the smithy", "lumber": "the lumber yard"}
_CROP_WORDS = {"wheat": "wheat", "carrots": "carrots", "potatoes": "potatoes", "beetroots": "beetroot"}
_ANIMAL_WORDS = {"cow": "cows", "sheep": "sheep", "pig": "pigs", "chicken": "chickens"}
_NEAR_TRADE = {
    "church": "We hear the bell every morning, whether we like it or not. (o_O)",
    "bakery": "The smell of fresh bread wakes us up. Best alarm ever. (*´▽`*)",
    "smith": "The hammering starts at sunrise. We have stopped complaining. Mostly. (-_-;)",
    "lumber": "There is always sawdust on our doorstep. (¬_¬)",
}
_NEIGHBOUR_JOKES = (
    "The {family} family next door snores so loudly that our cat moved out. (=ↀωↀ=)",
    "The {family} family next door keeps borrowing our ladder. It has been a year. (^_^;)",
    "We share a fence with the {family} family. They say it is theirs. It is ours. (¬‿¬)",
    "The {family} family next door bakes terrible pies and gives them to everyone. (>_<)",
)
_CLOSINGS = (
    "Life in {town} is good. (^_^)",
    "If you found this book: hello! Please put it back. (・ω・)ノ",
    "Note to self: fix the roof before winter. Again. (-_-)",
)


def _direction(dx: float, dz: float) -> str:
    return _COMPASS[round(math.atan2(dz, dx) / (math.pi / 4)) % 8]


def _centre(p: Placement) -> tuple[float, float]:
    return (p.footprint.offset.x + p.footprint.size.x / 2.0, p.footprint.offset.y + p.footprint.size.y / 2.0)


def writeHouseholdBooks(
    blueprint: Blueprint,
    seed: int | None,
    townName: str,
    fields: list,
    lamps: int = 0,
    names: list[str] | None = None,
    walled: bool = False,
) -> dict[int, str]:
    """Give every building without a book a diary (houses) or ledger (trades).

    fields: the town's ``amenities.Field`` list (crop fields and pastures).
    lamps:  how many lantern posts line the streets.
    walled: the town has a wall, with the fields outside it.
    Returns placement index -> resident's full name for every building, including those
    that kept a ``story.md`` book (its author) and the unfinished house (no book).
    """
    rng = random.Random(seed)
    if names is None:
        names = loadNames(Path(__file__).resolve().parent.parent / "building" / NAMES_FILE)
    plaza = blueprint.squares[0]
    cx = plaza.offset.x + plaza.size.x / 2.0
    cz = plaza.offset.y + plaza.size.y / 2.0
    placements = blueprint.placements
    houses = [i for i, p in enumerate(placements) if p.typeName == "chalet"]

    # A family for every building: first names from names.txt, surnames never repeat while
    # there are enough of them.
    surnames = list(_SURNAMES)
    rng.shuffle(surnames)
    residents: dict[int, str] = {}
    families: dict[int, str] = {}
    for i, p in enumerate(placements):
        if p.book is not None:
            residents[i] = p.book.author
            families[i] = p.book.author.split()[-1]
            continue
        surname = surnames[i % len(surnames)]
        residents[i] = f"{rng.choice(names)} {surname}"
        families[i] = surname

    def where(p: Placement) -> tuple[str, int]:
        mx, mz = _centre(p)
        return _direction(mx - cx, mz - cz), int(round(math.hypot(mx - cx, mz - cz)))

    def nearest(p: Placement, others: list[int]) -> tuple[int, int] | None:
        mx, mz = _centre(p)
        best = None
        for j in others:
            if placements[j] is p:
                continue
            ox, oz = _centre(placements[j])
            d = int(round(math.hypot(ox - mx, oz - mz)))
            if best is None or d < best[1]:
                best = (j, d)
        return best

    def nearestField(p: Placement, pasture: bool):
        mx, mz = _centre(p)
        best = None
        for f in fields:
            if (f.animal is not None) != pasture:
                continue
            fx = f.rect.offset.x + f.rect.size.x / 2.0
            fz = f.rect.offset.y + f.rect.size.y / 2.0
            d = math.hypot(fx - mx, fz - mz)
            if best is None or d < best[0]:
                best = (d, f, _direction(fx - mx, fz - mz))
        return best

    trades = [i for i, p in enumerate(placements) if p.typeName != "chalet"]
    for i, p in enumerate(placements):
        if p.book is not None or p.unfinished:
            continue
        spot = doorChestSpot(p.info)
        if spot is None:
            continue  # no room by the door: this building gets no book
        first, family = residents[i].split()[0], families[i]
        direction, distance = where(p)
        paragraphs: list[str] = []
        if p.typeName == "chalet":
            title = f"The {family} Family Diary"
            paragraphs.append(
                f"Diary of {residents[i]}. Our house stands {distance} steps {direction} of the "
                f"well in {townName}. {rng.choice(('(^_^)', '(・ω・)', '(^▽^)'))}"
            )
            if p.level > 0:
                paragraphs.append(
                    "We pulled down our first little cottage and built this bigger home on the "
                    "same plot. My back still hurts. (>_<)"
                )
            near = nearest(p, trades)
            if near is not None and near[1] <= 40:
                trade = placements[near[0]].typeName
                paragraphs.append(
                    f"{_TRADE_WORDS.get(trade, 'The ' + trade).capitalize()} is only {near[1]} steps "
                    f"away. {_NEAR_TRADE.get(trade, '')}".rstrip()
                )
            field = nearestField(p, pasture=False)
            if field is not None:
                paragraphs.append(
                    f"Our field of {_CROP_WORDS.get(field[1].crop, field[1].crop)} lies to the "
                    f"{field[2]}, {'out past the wall' if walled else 'past the last houses'}. "
                    "Weeding it is my job. Hooray. (-_-)"
                )
            pasture = nearestField(p, pasture=True)
            if pasture is not None and rng.random() < 0.5:
                paragraphs.append(
                    f"The {_ANIMAL_WORDS.get(pasture[1].animal, pasture[1].animal)} in the pasture to "
                    f"the {pasture[2]} escaped again today. Took us all afternoon. (ﾟДﾟ;)"
                )
            neighbour = nearest(p, houses)
            if neighbour is not None and neighbour[1] <= 30 and families[neighbour[0]] != family:
                paragraphs.append(rng.choice(_NEIGHBOUR_JOKES).format(family=families[neighbour[0]]))
            paragraphs.append(rng.choice(_CLOSINGS).format(town=townName))
        elif p.typeName == "church":
            title = f"{first}'s Parish Book"
            paragraphs.append(
                f"Parish book of {residents[i]}, priest of the church {distance} steps {direction} "
                f"of the well in {townName}."
            )
            paragraphs.append(
                f"{len(houses)} families in the parish. Sunday attendance: about half. The other "
                "half say they were busy. (-人-)"
            )
            paragraphs.append("Donations welcome. Snoring during the sermon: not welcome. (-_-)")
        else:
            title = f"{first}'s Ledger"
            word = _TRADE_WORDS.get(p.typeName, f"the {p.typeName}")
            paragraphs.append(
                f"Ledger of {residents[i]}, keeper of {word}, {distance} steps {direction} of the "
                f"well in {townName}."
            )
            if p.typeName == "bakery":
                wheat = [f for f in fields if f.animal is None and f.crop == "wheat"]
                paragraphs.append(
                    (f"Flour comes from the {len(wheat)} wheat field{'s' if len(wheat) > 1 else ''} "
                     "outside town. " if wheat else "No wheat fields yet, so flour comes from far away. ")
                    + "Loaves baked: lots. Loaves burnt: only a few. (^_^;)"
                )
            elif p.typeName == "smith":
                paragraphs.append(
                    (f"Iron for the {lamps} street lanterns: all from this forge. " if lamps else "")
                    + "Horseshoes made: too many to count. Thanks received: two. (￣ヘ￣)"
                )
            elif p.typeName == "lumber":
                paragraphs.append(
                    f"Timber sold for {len(houses)} houses so far. Every roof in {townName} comes from "
                    "this yard, and every splinter in my hands too. (>_<)"
                )
            paragraphs.append("Business is good. Please pay on time. (｀・ω・´)")
        pages = _paginate([line for paragraph in paragraphs for line in (paragraph, "")], Path(title), title)
        placements[i] = replace(p, book=Book(
            title=title, author=residents[i], pages=pages, chestPos=spot[0], chestFacing=spot[1],
        ))
    return residents
