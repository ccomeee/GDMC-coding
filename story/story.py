"""Building stories: written books put into a new chest just inside each generated building's door.

Files
-----
* ``building/<folder>/story.md``  stories for the structures in that folder (optional).
* ``building/names.txt``          resident names, one per line, used for ``{name}``.

``story.md`` format (see ``building/story_example.md``)::

    Anything before the first "## " heading is ignored (notes for the writers).

    ## {name}'s forge          <- book title, at most 32 characters after filling the name
    First paragraph ...

    Second paragraph ...
    ---                        <- forces a new page
    More text ...

    ## Another story
    ...

Placeholders: ``{name}`` is the resident's name; write ``{{`` / ``}}`` for literal braces.
Paragraphs are packed into pages of at most ``PAGE_CHAR_LIMIT`` characters.

Assignment: every building draws a story from its folder and a name from ``names.txt``.
Both are shuffled decks, so repeats only happen once every story / name has been used.
"""

from __future__ import annotations

import json
import random
import string
from dataclasses import dataclass
from pathlib import Path

from gdpc.vector_tools import ivec3
from nbt import nbt


__all__ = [
    "Book",
    "PAGE_CHAR_LIMIT",
    "Story",
    "StoryTeller",
    "loadNames",
    "loadStories",
]

STORY_FILE = "story.md"
NAMES_FILE = "names.txt"
# Characters per book page. A page shows 14 lines of about 19 English characters; word wrap
# wastes some, so 200 leaves a margin. Tune this after checking real books in game.
PAGE_CHAR_LIMIT = 200
MAX_PAGES = 100
MAX_TITLE_LENGTH = 32  # Minecraft rejects longer written-book titles
_PLACEHOLDERS = {"name"}


# ---- Data ---------------------------------------------------------------------------------

@dataclass(frozen=True)
class Story:
    """One story template; ``{name}`` is filled in per building."""

    source: Path
    title: str
    pages: tuple[str, ...]

    def usesName(self) -> bool:
        return any(
            field == "name"
            for text in (self.title, *self.pages)
            for _, field, _, _ in string.Formatter().parse(text)
        )


@dataclass(frozen=True)
class Book:
    """A filled-in story and where it goes: a new chest is placed at ``chestPos`` (relative
    structure position, just inside the entrance), its front facing ``chestFacing`` (relative
    to the unrotated structure), with the book inside."""

    title: str
    author: str
    pages: tuple[str, ...]
    chestPos: ivec3
    chestFacing: str = "north"

    def itemSNBT(self) -> str:
        """The written book as an item compound (without Slot) for 1.20.5+ item components."""
        title = json.dumps(self.title, ensure_ascii=False)
        author = json.dumps(self.author, ensure_ascii=False)
        pages = ",".join(json.dumps(page, ensure_ascii=False) for page in self.pages)
        content = f"{{title:{title},author:{author},pages:[{pages}],resolved:1b}}"
        return (
            '{id:"minecraft:written_book",count:1,'
            f'components:{{"minecraft:written_book_content":{content}}}}}'
        )


# ---- Loading ------------------------------------------------------------------------------

def _paginate(body: list[str], source: Path, title: str) -> tuple[str, ...]:
    """Pack paragraphs into pages; a ``---`` line forces a page break."""
    pages: list[str] = []
    current = ""

    def flush() -> None:
        nonlocal current
        if current:
            pages.append(current)
            current = ""

    def addParagraph(paragraph: str) -> None:
        nonlocal current
        while len(paragraph) > PAGE_CHAR_LIMIT:  # a paragraph longer than a page is split
            flush()
            cut = paragraph.rfind(" ", 0, PAGE_CHAR_LIMIT + 1)  # between words, if there is a space
            if cut <= 0:
                cut = PAGE_CHAR_LIMIT
            pages.append(paragraph[:cut].rstrip())
            paragraph = paragraph[cut:].lstrip()
        candidate = f"{current}\n\n{paragraph}" if current else paragraph
        if len(candidate) > PAGE_CHAR_LIMIT:
            flush()
            candidate = paragraph
        current = candidate

    paragraph: list[str] = []
    for line in [*body, ""]:
        stripped = line.strip()
        if stripped == "---" or not stripped:
            if paragraph:
                addParagraph("\n".join(paragraph))
                paragraph = []
            if stripped == "---":
                flush()
        else:
            paragraph.append(stripped)
    flush()

    if not pages:
        msg = f"{source}: story {title!r} has no text"
        raise ValueError(msg)
    if len(pages) > MAX_PAGES:
        msg = f"{source}: story {title!r} has {len(pages)} pages, at most {MAX_PAGES} allowed"
        raise ValueError(msg)
    return tuple(pages)


def _checkPlaceholders(source: Path, text: str) -> None:
    try:
        fields = {field for _, field, _, _ in string.Formatter().parse(text) if field is not None}
    except ValueError as error:  # e.g. a single "{"
        msg = f"{source}: bad braces in {text[:40]!r} ({error}); write {{{{ for a literal brace"
        raise ValueError(msg) from error
    unknown = fields - _PLACEHOLDERS
    if unknown:
        msg = f"{source}: unknown placeholder(s) {sorted(unknown)}; only {{name}} is supported"
        raise ValueError(msg)


def loadStories(path: Path) -> list[Story]:
    """Parse a ``story.md`` file into stories (see the module docstring for the format)."""
    stories: list[Story] = []
    title: str | None = None
    body: list[str] = []

    def finish() -> None:
        if title is not None:
            if not title:
                msg = f"{path}: a story has an empty '## ' title"
                raise ValueError(msg)
            _checkPlaceholders(path, title)
            for line in body:
                _checkPlaceholders(path, line)
            stories.append(Story(path, title, _paginate(body, path, title)))

    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            finish()
            title, body = line[3:].strip(), []
        elif title is not None:
            body.append(line)
    finish()

    if not stories:
        msg = f"{path}: no stories found; each story starts with a '## title' line"
        raise ValueError(msg)
    return stories


def loadNames(path: Path) -> list[str]:
    """Resident names, one per line; blank lines and lines starting with '#' are ignored."""
    names = [
        line.strip() for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    if not names:
        msg = f"{path}: no names found"
        raise ValueError(msg)
    for name in names:
        _checkPlaceholders(path, name)  # a name with braces would break formatting
    return names


# ---- Assignment ---------------------------------------------------------------------------

class _Deck:
    """Draw items in random order; reshuffle only after every item was used once."""

    def __init__(self, items: list, rng: random.Random) -> None:
        self.items = list(items)
        self.rng = rng
        self.pile: list = []

    def draw(self):
        if not self.pile:
            self.pile = list(self.items)
            self.rng.shuffle(self.pile)
        return self.pile.pop()


class StoryTeller:
    """Gives each building a book: a story from its folder, a resident name and a chest by the door."""

    def __init__(self, seed: int | None = None) -> None:
        self.rng = random.Random(seed)
        self._stories: dict[Path, _Deck | None] = {}
        self._names: dict[Path, _Deck] = {}

    def _storyDeck(self, folder: Path) -> _Deck | None:
        if folder not in self._stories:
            path = folder / STORY_FILE
            self._stories[folder] = _Deck(loadStories(path), self.rng) if path.is_file() else None
        return self._stories[folder]

    def _nameDeck(self, path: Path) -> _Deck:
        if path not in self._names:
            if not path.is_file():
                msg = f"Stories use {{name}} but {path} does not exist"
                raise FileNotFoundError(msg)
            self._names[path] = _Deck(loadNames(path), self.rng)
        return self._names[path]

    def check(self, structurePath: Path, struct: nbt.NBTFile) -> None:
        """Validate the stories for one structure before any building starts."""
        deck = self._storyDeck(structurePath.parent)
        if deck is None:
            return
        namesPath = structurePath.parent.parent / NAMES_FILE
        usesName = any(story.usesName() for story in deck.items)
        longest = max(self._nameDeck(namesPath).items, key=len) if usesName else ""
        for story in deck.items:
            title = story.title.format(name=longest)
            if len(title) > MAX_TITLE_LENGTH:
                msg = (
                    f"{story.source}: title {title!r} is {len(title)} characters with the longest "
                    f"name; Minecraft allows at most {MAX_TITLE_LENGTH}"
                )
                raise ValueError(msg)

    def bookFor(
        self, structurePath: Path, struct: nbt.NBTFile, spot: tuple[ivec3, str] | None,
    ) -> Book | None:
        """A filled-in book for one building, or None when its folder has no ``story.md``.

        spot: ``(relative position, facing)`` of the new chest by the door that will hold the
        book (``blueprint.doorChestSpot``); None = no room by the door, so no book.
        """
        self.check(structurePath, struct)
        deck = self._storyDeck(structurePath.parent)
        if deck is None or spot is None:
            return None
        story: Story = deck.draw()
        name = self._nameDeck(structurePath.parent.parent / NAMES_FILE).draw() if story.usesName() else ""
        return Book(
            title=story.title.format(name=name),
            author=name or "Unknown",
            pages=tuple(page.format(name=name) for page in story.pages),
            chestPos=spot[0],
            chestFacing=spot[1],
        )
