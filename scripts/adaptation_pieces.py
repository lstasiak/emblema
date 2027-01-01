"""The pieces of a fine-tuning run as a plan writes them: what each makes and what it needs.

A piece is a line, ``label command arguments...``. Among its arguments ``@IN@`` stands for the
directory of the run's inputs and ``@OUT@`` for the directory of its products. It names its own
product once, ``--out @OUT@/<path>``, needs every piece whose product its other arguments
name, and reads each input it names as ``@IN@/<path>``. ``adaptation_cell.py`` reads a plan's
pieces to refuse a plan no run could keep, and ``adaptation_run.py`` reads the same lines to
run them, over the inputs laid for them: a piece is then known by the bytes of the inputs it
names, so inputs laid beside them later leave it what it was. A command therefore reads nothing
among the inputs outside the paths it is given: no file beside a named one.
"""

import hashlib
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

OUT = "@OUT@"
IN = "@IN@"
# Where an earlier cell kept its fits and its results: a plan written for it is refused whole.
RETIRED = ("@F@", "@W@")
# A label names files: plain, and never a directory's own name.
LABEL = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*")


@dataclass(frozen=True, kw_only=True)
class Piece:
    """One process of a run and what it makes.

    Attributes:
        label: Its name in the ledger and in its logs.
        kind: The command it is run with.
        arguments: The command's arguments, the places still to be filled.
        product: What it makes, a file or a directory, relative to the products' directory.
        needs: The labels of the pieces whose products it reads.
        reads: A digest of the bytes it reads among the inputs, or nothing where no inputs
            were laid or it names none.
    """

    label: str
    kind: str
    arguments: tuple[str, ...]
    product: str
    needs: tuple[str, ...]
    reads: str = ""

    @property
    def command(self) -> str:
        """Which piece this is whatever it is called: a digest of what it runs and reads."""
        said = "\0".join((self.kind, *self.arguments, self.reads))
        return hashlib.sha256(said.encode()).hexdigest()[:16]

    def filled(self, *, inputs: Path, out: Path) -> list[str]:
        """The arguments with the inputs' and the products' directories in their places."""
        return [word.replace(IN, str(inputs)).replace(OUT, str(out)) for word in self.arguments]


def pieces_of(
    text: str, earlier: Sequence[Piece] = (), *, inputs: Path | None = None
) -> tuple[Piece, ...]:
    """A stage's pieces, one a line as ``label kind arguments...``, a line's end escaped or not.

    With ``inputs``, the directory laid for the run, each piece is known by what it reads there:
    the bytes under each ``@IN@/<path>`` it names, by their names within that path, so that the
    same files laid elsewhere, or beside other inputs, leave the piece the same one.

    Raises:
        SystemExit: If a label is malformed or named twice; a line holds a quote or what a shell
            would read; a piece names a retired place, no product or several, a product outside
            the products' directory, inside another's or named twice; an argument names an input
            other than as a path within the inputs, or a product no earlier stage makes.
    """
    lines = [
        line.strip()
        for line in text.replace("\\\n", " ").splitlines()
        if line.strip() and not line.startswith("#")
    ]
    if any(re.search(r"[\"'`$\\]", line) for line in lines):
        raise SystemExit("a piece's arguments are words: no quote, no shell")
    makers = {piece.product: piece.label for piece in earlier}
    contents: dict[str, str] = {}
    pieces: list[Piece] = []
    for line in lines:
        label, *rest = line.split()
        taken = {piece.label for piece in (*earlier, *pieces)}
        if LABEL.fullmatch(label) is None or label in taken:
            raise SystemExit(f"labels must be plain and named once: {label}")
        if not rest:
            raise SystemExit(f"{label} names no command")
        kind, *arguments = rest
        if any(place in word for word in arguments for place in RETIRED):
            raise SystemExit(f"{label} names {' or '.join(RETIRED)}: products go under {OUT}")
        product = _product(label, arguments)
        named = _inputs(label, arguments)
        needs: list[str] = []
        for at, word in enumerate(arguments):
            if OUT not in word or (at > 0 and arguments[at - 1] == "--out"):
                continue
            needed = makers.get(word.removeprefix(f"{OUT}/")) if word.startswith(OUT) else None
            if needed is None:
                raise SystemExit(f"{label} reads {word}, which no earlier stage makes")
            if needed not in needs:
                needs.append(needed)
        pieces.append(
            Piece(
                label=label,
                kind=kind,
                arguments=tuple(arguments),
                product=product,
                needs=tuple(needs),
                reads="" if inputs is None else _reads(inputs, named, contents),
            )
        )
    products = [Path(piece.product).parts for piece in (*earlier, *pieces)]
    for at, one in enumerate(products):
        for other in products[at + 1 :]:
            if one[: len(other)] == other or other[: len(one)] == one:
                raise SystemExit(f"{'/'.join(one)} and {'/'.join(other)} are not two products")
    return tuple(pieces)


def _product(label: str, arguments: Sequence[str]) -> str:
    named = [arguments[at + 1] for at, word in enumerate(arguments[:-1]) if word == "--out"]
    if len(named) != 1 or arguments[-1] == "--out":
        raise SystemExit(f"{label} names its product once, with --out")
    place, _, path = named[0].partition("/")
    if place != OUT or not _within(path):
        raise SystemExit(f"{label} makes {named[0]}, not a path under {OUT}")
    return path


def _within(path: str) -> bool:
    """Whether a path names something inside its directory, and only by going down."""
    return bool(path) and not any(part in ("", ".", "..") for part in path.split("/"))


def _inputs(label: str, arguments: Sequence[str]) -> tuple[str, ...]:
    """The paths within the inputs the piece names, in the order it names them.

    Raises:
        SystemExit: If a word names the inputs other than as a path within them: that read
            would escape the directory, or what the piece is known by.
    """
    named = []
    for word in arguments:
        if IN not in word:
            continue
        place, _, path = word.partition("/")
        if place != IN or IN in path or not _within(path):
            raise SystemExit(f"{label} reads {word}, not a path under {IN}")
        named.append(path)
    return tuple(named)


def _reads(inputs: Path, named: Sequence[str], contents: dict[str, str]) -> str:
    """A digest of the bytes the piece reads, none where it names no input.

    Each path counts by its name in the piece's arguments and its files' names within it, never
    by where the inputs lie. ``contents`` keeps each path's digest for the stage's other pieces.
    """
    if not named:
        return ""
    for path in named:
        if path not in contents:
            contents[path] = _contents(inputs / path)
    said = "\n".join(f"{path}\0{contents[path]}" for path in named)
    return hashlib.sha256(said.encode()).hexdigest()


def _contents(path: Path) -> str:
    """A file's bytes, or a directory's files by their names within it; or that it is missing."""
    if path.is_file():
        return f"file {_bytes(path)}"
    if not path.is_dir():
        return "missing"
    files = sorted(
        (p.relative_to(path).as_posix(), _bytes(p)) for p in path.rglob("*") if p.is_file()
    )
    listed = "\n".join(f"{name}\0{digest}" for name, digest in files)
    return f"directory {hashlib.sha256(listed.encode()).hexdigest()}"


def _bytes(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()
