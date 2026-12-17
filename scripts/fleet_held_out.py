r"""The one door to the turbines and years held unread.

Six turbines of Kelmarsh and Penmanshiel, ten of Hill of Towie and every hour from 2023 on wait
for one reading, declared before it is made. The scripts that write or load their hourly
values, and those that read the cells made of them, ask here first, and are answered only where
the declaration was merged before the values were opened:

    uv run scripts/fleet_held_out.py check --opened-by COMMIT

``COMMIT`` is the commit on the remote's main branch that brought the declaration, the section of
``docs/verification/fleet-held-out-reading.md`` headed "declared before the run". Pull requests
are squashed, so a branch's commit is never an ancestor of main: the door asks for the commit
main itself holds, the first to carry the heading, and for the section to stand at the tree's
head byte for byte as that commit wrote it. The tree must hold no change and no file git does
not know. ``check`` says whether the door would open and writes nothing.

    uv run --env-file .env.r2 scripts/fleet_held_out.py publish --farm kelmarsh \\
        --turbines held --adopts KEY CHECKSUM --opened-by COMMIT

``publish`` publishes a farm's turbines in the months of the years held unread, in the scores
and the vocabulary of the publication ``--adopts`` names, so that nothing is fitted: the farm's
turbines ``held`` unread, those ``read`` before, or turbines named. Every other month of theirs
is cut by name, and a turbine held unread is published in no month before those years. With
``--from`` and ``--until`` it publishes other months, for a trial on months already read; a
turbine held unread or a month from 2023 on is published behind the door alone. The manifest's
key and checksum are added to ``data/report/l60c/chain.txt``.

An opening is a line in ``data/report/l60c/opened.jsonl``: when, the declaration, the head, the
section's digest, the command, and what changed since the declaration of ``scripts/``, ``src/``
and the locked packages. A directory of opened values carries ``opened.json`` naming its
declaration, and a loader that meets one asks the door again, so values opened under one
declaration never load under another. The cells made of opened hours hold their targets: a
directory of them is marked too, and read for a loss only once the log holds the declared
reading. The door is a record, not a lock: a file can be read past it, and the remote's merge
time and the store's stamps on what was published are the witnesses of the order.

Standard library alone, so that it loads where the package does not.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
# Run from anywhere: a publication reaches the package and the sibling scripts from the root.
sys.path.insert(0, str(REPO_ROOT))
NOTE = "docs/verification/fleet-held-out-reading.md"
DECLARED = re.compile(r"^## \d{4}-\d{2}-\d{2} — declared before the run: .+$", re.MULTILINE)
SECTION = re.compile(r"^## ", re.MULTILINE)
MAIN = "refs/remotes/origin/main"
LOG = Path("data/report/l60c/opened.jsonl")
SIDECAR = "opened.json"
CHAIN = Path("data/report/l60c/chain.txt")
# The months of the years held unread, as a turbine's units are keyed.
FIRST_HELD_MONTH, MONTH_AFTER_HELD = "2023-01", "2025-01"
# What an opening names when it changed after the declaration: a reader may need a fix on a
# file nothing had seen, or a package another lock, and the record says so.
WATCHED = ("scripts", "src", "uv.lock")

_OPENED: dict[tuple[Path, str], Opening] = {}


class HeldUnreadError(ValueError):
    """A turbine or a year held unread was asked for, and the door did not open."""


@dataclass(frozen=True)
class Opening:
    """A declaration found merged before the values it opens, as the tree's head holds it.

    Attributes:
        tree: The checkout the door opened in, whose log holds the opening.
        declaration: The commit on the remote's main branch that brought the declaration.
        head: The commit the tree stands at.
        section: The digest of the declaration's section, ``sha256:<hex>``.
        changed: The files of ``WATCHED`` that differ between the declaration and the head.
    """

    tree: Path
    declaration: str
    head: str
    section: str
    changed: tuple[str, ...]


def _git(tree: Path, *arguments: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *arguments], cwd=tree, capture_output=True, text=True, check=False
    )


def _said(tree: Path, *arguments: str) -> str:
    done = _git(tree, *arguments)
    if done.returncode != 0:
        raise HeldUnreadError(f"git {' '.join(arguments)} failed: {done.stderr.strip()}")
    return done.stdout.strip()


def _note_at(tree: Path, commit: str) -> str | None:
    """The note as ``commit`` holds it, or nothing where it holds none."""
    done = _git(tree, "show", f"{commit}:{NOTE}")
    return done.stdout if done.returncode == 0 else None


def declared_section(note: str) -> str:
    """The declaration's section of the note: from its heading to the next section's.

    The blank lines that part it from a section written after it are no part of it, so a
    result appended to the note leaves the declaration as it was.

    Raises:
        HeldUnreadError: If the note holds no declaration, or more than one.
    """
    headings = list(DECLARED.finditer(note))
    if len(headings) != 1:
        raise HeldUnreadError(f"{NOTE} holds {len(headings)} declarations, not one")
    start = headings[0].start()
    following = SECTION.search(note, headings[0].end())
    return note[start : following.start() if following else len(note)].rstrip() + "\n"


def digest_of(text: str) -> str:
    return f"sha256:{hashlib.sha256(text.encode()).hexdigest()}"


def opened(declaration: str, *, tree: Path = REPO_ROOT, logged: bool = True) -> Opening:
    """The opening ``declaration`` gives at the tree's head, written to the log once a process.

    Raises:
        HeldUnreadError: If the tree holds a change or a file git does not know; if
            ``declaration`` names no commit, or one that is no ancestor of the head or of the
            remote's main branch; if it did not bring the declaration, which its parent
            already held; or if the declaration reads otherwise at the head.
    """
    named = _git(tree, "rev-parse", "--verify", "--quiet", f"{declaration}^{{commit}}")
    if named.returncode != 0:
        raise HeldUnreadError(f"{declaration} names no commit of this tree")
    commit = named.stdout.strip()
    key = (tree.resolve(), commit)
    if key in _OPENED:
        return _OPENED[key]
    # Without its history a clone cannot say what a commit's parent held, nor what changed since.
    if _said(tree, "rev-parse", "--is-shallow-repository") != "false":
        raise HeldUnreadError("the tree is a shallow clone: the door needs its history")
    if _git(tree, "rev-parse", "--verify", "--quiet", f"{commit}^").returncode != 0:
        raise HeldUnreadError(f"{commit[:9]} has no parent to show what stood before it")
    head = _said(tree, "rev-parse", "HEAD")
    changes = _said(tree, "status", "--porcelain", "--untracked-files=all")
    if changes:
        raise HeldUnreadError(
            f"the tree holds what no commit does: {changes.splitlines()[0].strip()}"
            f"{' and more' if len(changes.splitlines()) > 1 else ''}"
        )
    for name, of in (("the tree's head", "HEAD"), ("the remote's main branch", MAIN)):
        if _git(tree, "merge-base", "--is-ancestor", commit, of).returncode != 0:
            raise HeldUnreadError(f"{commit[:9]} is no ancestor of {name}")
    then = _note_at(tree, commit)
    if then is None:
        raise HeldUnreadError(f"{commit[:9]} holds no {NOTE}")
    section = declared_section(then)
    before = _note_at(tree, f"{commit}^")
    if before is not None and DECLARED.search(before):
        raise HeldUnreadError(
            f"the declaration stood before {commit[:9]}: name the commit that brought it"
        )
    now = _note_at(tree, "HEAD")
    if now is None or declared_section(now) != section:
        raise HeldUnreadError(f"the declaration reads otherwise at the head than at {commit[:9]}")
    changed = _said(tree, "diff", "--name-only", commit, "HEAD", "--", *WATCHED)
    opening = Opening(key[0], commit, head, digest_of(section), tuple(changed.splitlines()))
    if logged:
        _OPENED[key] = opening
        record(opening, {"purpose": "opened"})
    return opening


def record(opening: Opening, what: Mapping[str, object]) -> None:
    """One line of the log: the opening, the command, and ``what`` it is for, in counts alone.

    The line goes to the standard error too, so that a machine whose tree is thrown away keeps
    it in what the run prints.
    """
    line = json.dumps(
        {
            "at": datetime.now(UTC).isoformat(timespec="seconds"),
            "declaration": opening.declaration,
            "head": opening.head,
            "section": opening.section,
            "changed": list(opening.changed),
            "argv": [Path(sys.argv[0]).name, *sys.argv[1:]],
            **what,
        },
        sort_keys=True,
    )
    path = opening.tree / LOG
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        handle.write(line + "\n")
    print(f"held-out opening: {line}", file=sys.stderr, flush=True)


def _lines(purpose: str, tree: Path, declaration: str | None = None) -> list[dict[str, object]]:
    path = tree / LOG
    if not path.exists():
        return []
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return [
        r for r in rows if r.get("purpose") == purpose and declaration in (None, r["declaration"])
    ]


def recorded(purpose: str, opening: Opening) -> int:
    """How many lines of the opening's log name ``purpose`` under its declaration."""
    return len(_lines(purpose, opening.tree, opening.declaration))


def ever(purpose: str, tree: Path) -> int:
    """How many lines of the tree's log name ``purpose``, under any declaration.

    What is read once is read once whichever commit declared it: a declaration taken back and
    brought again by another commit opens no second reading.
    """
    return len(_lines(purpose, tree))


def logged(purpose: str, opening: Opening, field: str, value: object) -> bool:
    """Whether the last line of ``purpose`` under the opening's declaration holds the value."""
    mine = _lines(purpose, opening.tree, opening.declaration)
    return bool(mine) and mine[-1].get(field) == value


def mark(directory: Path, opening: Opening) -> None:
    """Name the declaration the directory's values were opened under.

    Raises:
        HeldUnreadError: If the directory names another declaration already: what was opened
            under one is not made over under another.
    """
    stated = {"declaration": opening.declaration, "section": opening.section}
    sidecar = directory / SIDECAR
    if sidecar.exists() and json.loads(sidecar.read_text()) != stated:
        raise HeldUnreadError(f"{directory} was opened under another declaration")
    directory.mkdir(parents=True, exist_ok=True)
    sidecar.write_text(json.dumps(stated, indent=2) + "\n")


def opening_of(directory: Path, *, tree: Path = REPO_ROOT) -> Opening | None:
    """The opening the directory's values load under, or nothing where it holds none opened.

    Raises:
        HeldUnreadError: If the door does not open for the declaration the directory names,
            or that declaration reads otherwise than when the directory was written.
    """
    sidecar = directory / SIDECAR
    if not sidecar.exists():
        return None
    stated = json.loads(sidecar.read_text())
    opening = opened(str(stated["declaration"]), tree=tree)
    if opening.section != stated["section"]:
        raise HeldUnreadError(f"{directory} was opened under another declaration")
    return opening


def read_for_a_loss(directory: Path, *, tree: Path = REPO_ROOT) -> Opening | None:
    """The opening a directory's cells are read for a loss under, or nothing where none is.

    Cells made of opened hours hold the targets of the turbines held unread. They are read
    against an answer once the declared reading has begun, which its line in the log says.

    Raises:
        HeldUnreadError: If the directory holds such cells and the log holds no reading, or
            the directory's door does not open.
    """
    opening = opening_of(directory, tree=tree)
    if opening is not None and not recorded("read", opening):
        raise HeldUnreadError(
            f"{directory} holds the cells of opened turbines: the declared reading reads them first"
        )
    return opening


MONTH = re.compile(r"\d{4}-(0[1-9]|1[0-2])")


def months_cut(units: Sequence[str], first: str, until: str) -> tuple[list[str], list[str]]:
    """A turbine's months published, those from ``first`` to before ``until``, and those cut.

    Raises:
        ValueError: If no month is left to publish.
    """
    kept = [unit for unit in units if first <= unit.partition("/")[2] < until]
    if not kept:
        raise ValueError(f"no month from {first} to before {until} among {len(units)}")
    return kept, [unit for unit in units if unit not in kept]


def door_needed(turbines: Sequence[str], held: Sequence[str], first: str, until: str) -> bool:
    """Whether a publication of the turbines' months opens what is held unread.

    Raises:
        HeldUnreadError: If a turbine held unread is asked for in a month before the years
            held unread, which no reading opens, or a month from their end on is asked for.
    """
    if not (MONTH.fullmatch(first) and MONTH.fullmatch(until)):
        raise HeldUnreadError(f"months are named YYYY-MM, not {first!r} and {until!r}")
    unread = sorted(set(turbines).intersection(held))
    if unread and first < FIRST_HELD_MONTH:
        raise HeldUnreadError(
            f"turbines {unread} are published in no month before {FIRST_HELD_MONTH}"
        )
    if until > MONTH_AFTER_HELD:
        raise HeldUnreadError(f"no month from {MONTH_AFTER_HELD} on is published")
    return bool(unread) or until > FIRST_HELD_MONTH


def door_for(
    turbines: Sequence[str],
    held: Sequence[str],
    first: str,
    until: str,
    opened_by: str | None,
    *,
    tree: Path = REPO_ROOT,
) -> Opening | None:
    """The opening a publication of the turbines' months is made under, or nothing.

    Raises:
        HeldUnreadError: As ``door_needed`` and ``opened`` raise; or if a commit is named for a
            publication that opens nothing held unread, or none for one that does.
    """
    behind = door_needed(turbines, held, first, until)
    if behind != bool(opened_by):
        raise HeldUnreadError("--opened-by is given with what is held unread, and only then")
    return opened(opened_by, tree=tree) if opened_by else None


def publication_command(
    corpus: str, turbines: Sequence[str], excluded: Path, adopted: Sequence[str], held_out: str
) -> list[str]:
    """The publication of the corpus's turbines without the months ``excluded`` names.

    Hours of one hour every hour, in the scores and the vocabulary of the manifest adopted:
    its normalisation, bound, floor and cleaning come with its statistics, and none is named.
    A publication splits its units though nothing is fitted here; ``held_out`` names the one
    month set aside, so that no draw decides it and a few months can be published too.
    """
    subsets = [word for turbine in turbines for word in ("--subset", turbine)]
    return [
        *(sys.executable, "-m", "emblema.entrypoints.cli.publish_corpus", "--corpus", corpus),
        *subsets,
        *("--exclude-units", str(excluded), "--window", "1", "--stride", "1"),
        *("--statistics-from", *adopted, "--vocabulary-from", *adopted),
        *("--hold-out", held_out),
    ]


def publish(arguments: argparse.Namespace, tree: Path) -> None:  # pragma: no cover - the store
    from emblema.catalog.adapters.readers.greenbyte import GreenbyteCorpusReader
    from emblema.config.settings import Settings
    from emblema.entrypoints.configured import configured_store
    from emblema.shared.kernel.artifacts import ArtifactRef
    from emblema.shared.kernel.checksums import Checksum
    from scripts.fleet_hours import HELD_UNREAD

    farm = {
        "kelmarsh": GreenbyteCorpusReader.KELMARSH,
        "penmanshiel": GreenbyteCorpusReader.PENMANSHIEL,
    }[arguments.farm]
    held = sorted(HELD_UNREAD.intersection(farm.turbines))
    chosen = {"held": held, "read": [t for t in farm.turbines if t not in held]}
    turbines = [t for name in arguments.turbines for t in chosen.get(name, [name])]
    try:
        opening = door_for(
            turbines, held, arguments.first, arguments.until, arguments.opened_by, tree=tree
        )
        reader = GreenbyteCorpusReader(tree / "data" / "raw" / arguments.farm, farm, turbines)
        units = [str(unit.key) for unit in reader.read_units()]
        kept, cut = months_cut(units, arguments.first, arguments.until)
    except ValueError as refusal:
        raise SystemExit(f"closed: {refusal}") from refusal
    out = tree / arguments.out
    out.mkdir(parents=True, exist_ok=True)
    label = f"{arguments.farm}-{'-'.join(arguments.turbines)}"
    excluded = out / f"excluded-{label}.txt"
    excluded.write_text("".join(f"{unit}\n" for unit in cut))
    # What is published, by unit: the hours are averaged a turbine of these at a time.
    (out / f"published-{label}.txt").write_text("".join(f"{unit}\n" for unit in kept))
    command = publication_command(arguments.farm, turbines, excluded, arguments.adopts, kept[-1])
    print(f"publishing {len(kept)} months of {len(turbines)} turbines of {arguments.farm}")
    done = subprocess.run(command, cwd=tree, capture_output=True, text=True, check=False)
    (out / f"publish-{label}.out").write_text(done.stdout)
    (out / f"publish-{label}.log").write_text(done.stderr)
    named = [line for line in done.stdout.split() if line.startswith(("durable/", "sha256:"))]
    if done.returncode != 0 or len(named) != 2:
        raise SystemExit(f"the publication failed: see {out / f'publish-{label}.log'}")
    with (out / CHAIN.name).open("a") as chain:
        chain.write(f"{label} {named[0]} {named[1]}\n")
    # The manifest beside the chain: the trees read the publication's scores from it.
    store = configured_store(Settings())
    manifest = store.get(ArtifactRef(named[0], Checksum.parse(named[1])))
    (out / f"manifest-{label}.json").write_bytes(manifest)
    print(f"{label} {named[0]} {named[1]}")
    if opening is not None:
        record(
            opening,
            {
                "purpose": "publication",
                "farm": arguments.farm,
                "turbines": len(turbines),
                "months": len(kept),
                "manifest": named[1],
            },
        )


def main(argv: Sequence[str] | None = None, *, tree: Path = REPO_ROOT) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    checks = commands.add_parser("check", help="whether the door would open; writes nothing")
    checks.add_argument("--opened-by", required=True, metavar="COMMIT")
    publishes = commands.add_parser("publish", help="a farm's months in adopted scores")
    publishes.add_argument("--farm", choices=("kelmarsh", "penmanshiel"), required=True)
    publishes.add_argument(
        "--turbines", nargs="+", required=True, help="held, read, or turbines by name"
    )
    publishes.add_argument("--adopts", nargs=2, required=True, metavar=("KEY", "CHECKSUM"))
    publishes.add_argument("--from", dest="first", default=FIRST_HELD_MONTH, metavar="YYYY-MM")
    publishes.add_argument("--until", default=MONTH_AFTER_HELD, metavar="YYYY-MM")
    publishes.add_argument("--opened-by", metavar="COMMIT")
    publishes.add_argument("--out", type=Path, default=CHAIN.parent)
    arguments = parser.parse_args(argv)
    if arguments.command == "publish":
        publish(arguments, tree)
        return
    try:
        opening = opened(arguments.opened_by, tree=tree, logged=False)
    except HeldUnreadError as refusal:
        raise SystemExit(f"closed: {refusal}") from refusal
    print(
        f"open: the declaration of {opening.declaration[:9]} ({opening.section[:19]}…) at "
        f"{opening.head[:9]}, {len(opening.changed)} files of {', '.join(WATCHED)} changed since"
    )


if __name__ == "__main__":  # pragma: no cover
    main()
