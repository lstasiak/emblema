r"""Run a fine-tuning cell's pieces, each kept in the artifact store before it counts as done.

A machine rented by the hour may be taken away at any minute, so nothing a piece made is believed
until the store was given it. Once a piece's process ends well its product goes to the store as
one transient archive, and only then the ledger says the piece is published: where the archive
is, which piece it is by what it runs and reads, and which of the needed products it was made
from. A piece is current while it is published as the plan now has it, made from the current
products of the pieces it needs: an answer of a fit since redone is not, nor a piece whose
arguments or the inputs it names changed under its name, whose earlier product is cleared
before it runs. Inputs laid beside those a piece names change nothing of it, so a later run may
lay more of them — the answers' cells, made after the fits — and the fits stand.

A piece whose process runs for hours may mark, inside its product, points it could go on from
(``adaptation_kept.py``). The run looks for new marks as the process runs, and after it ends
badly, and keeps each point's paths in the store as an archive of its own, every file included,
and the ledger says so, a ``kept`` line. Before such a piece runs again — on this machine or
another — the points of its last line are laid back in its product's place, and the process goes
on from the latest; a point the store no longer gives lays none, and the piece starts afresh.

Before anything runs, the products the pieces still to run need are laid on the machine's disk:
one not there is fetched once, and one the store no longer holds is withdrawn, so that its piece
runs again. What no piece needs is not asked for: the ledger's word that it was published is
taken, and the day the store's rule expires it is said. The stages then run in order, several
pieces at once.

The ledger, each piece's logs and a table of where the run stands are written to the work
directory as the run goes; nothing made is copied there. Where that directory outlives the
machine (a mounted drive, the Mac's own disk) a run again goes on from it. Where it does not,
the run goes on from the ledger itself, which is put in the store each time a piece is
published and named in the output: ``--continues`` takes it. One run at a time works in a
products' directory, and while a piece of an earlier run still lives there no other starts.
Ending the run's process ends its pieces, each with all it started
(``pkill -f adaptation_run.py``; a notebook's interrupt may end the cell's shell alone). Run by
``adaptation_cell.py``'s cell:

    python scripts/adaptation_run.py --name NAME --commit SHA --platform colab \
        --work DIR --out DIR --inputs DIR --archives DIGEST [DIGEST ...] --kept-days 7 \
        --stage fits.txt --stage answers.txt --device cuda --workers 4 \
        --command "python -I scripts/fleet_chronos2_adapted.py"
"""

import argparse
import fcntl
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
import traceback
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from queue import Empty, SimpleQueue
from typing import IO, Protocol

# Run from anywhere: the sibling script modules live in this directory's package at the root.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.adaptation_kept import lineage, marks  # noqa: E402
from scripts.adaptation_pieces import Piece, pieces_of  # noqa: E402

REFERENCE = re.compile(r"transient/sha256/([0-9a-f]{64}) sha256:\1")
# The store's settings are no business of a piece's process.
STORE_PREFIX = "EMBLEMA_ARTIFACT_STORE__"
STOPPED = -int(signal.SIGTERM)
# After the pieces are stopped, what the store may still be given: the last products' minutes.
AFTER_THE_STOP = 600.0
# The ledger's own copy in the store is small and the next one replaces it: one short attempt.
QUICKLY = 120.0

Line = dict[str, object]


def say(text: str) -> None:
    """Print a line for whoever watches; with no one left to read it, the run goes on."""
    try:
        print(text, flush=True)
    except (OSError, ValueError):
        return


def digest_of(reference: str) -> str:
    """The digest a reference to a transient archive ends in.

    Raises:
        ValueError: If it is no such reference.
    """
    found = REFERENCE.fullmatch(reference)
    if found is None:
        raise ValueError(f"{reference!r} is no transient archive's key and checksum")
    return found[1]


def started(
    command: Sequence[str],
    *,
    environment: Mapping[str, str] | None = None,
    out: IO[str] | int,
    log: IO[str] | int,
    keeping: Sequence[int] = (),
) -> subprocess.Popen[str]:
    """The command as a process in a session of its own, which ``ended`` ends whole.

    ``keeping`` names open files the process keeps open: a lock held through one is held while
    the process lives.
    """
    return subprocess.Popen(
        list(command),
        env=None if environment is None else dict(environment),
        stdin=subprocess.DEVNULL,
        stdout=out,
        stderr=log,
        text=True,
        start_new_session=True,
        pass_fds=tuple(keeping),
    )


def ended(process: subprocess.Popen[str]) -> None:
    """End every process of the process's session: asked first if it still runs, then killed.

    Called for a process that ended by itself too, so that nothing it started outlives it.
    """
    asked = (signal.SIGKILL,) if process.poll() is not None else (signal.SIGTERM, signal.SIGKILL)
    for ask in asked:
        try:
            os.killpg(process.pid, ask)
        except (ProcessLookupError, PermissionError):
            # None of the session is left to signal; macOS says so of one with only the dead.
            return
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            continue


class Store(Protocol):
    """The artifact store as a run needs it: every call bounded, none raising."""

    def put(self, root: Path, paths: Sequence[str], exclude: Sequence[str]) -> str | None:
        """The reference of ``paths`` under ``root`` once archived there as one, or nothing."""
        ...

    def fetch(self, reference: str, destination: Path) -> bool:
        """Whether the archive was unpacked at ``destination``."""
        ...

    def holds(self, reference: str) -> bool | None:
        """Whether the store holds the archive, or nothing where it could not be asked."""
        ...


class ScriptStore:
    """The store through the repository's own scripts, each call a process under a limit.

    A transfer that stalls is ended at the limit and tried again after a pause, so a rented card
    is never held by a server that stopped answering, and a short outage does not cost a product.
    Past ``until`` no transfer is started or waited for, and one running is ended there.
    """

    def __init__(
        self,
        python: Sequence[str],
        *,
        limit: float,
        attempts: int = 3,
        pause: float = 30.0,
        until: float | None = None,
    ) -> None:
        self._python = list(python)
        self._limit = limit
        self._attempts = attempts
        self._pause = pause
        self._until = until

    def put(self, root: Path, paths: Sequence[str], exclude: Sequence[str]) -> str | None:
        command = ["scripts/put_archive.py", "--root", str(root), *paths]
        if exclude:
            command += ["--exclude", *exclude]
        # All the script prints is the reference: what it says to whoever watches goes elsewhere.
        return self._tried(command, lambda said: REFERENCE.fullmatch(said) is not None)

    def fetch(self, reference: str, destination: Path) -> bool:
        if REFERENCE.fullmatch(reference) is None:
            return False
        command = ["scripts/fetch_published.py", "archive", digest_of(reference), str(destination)]
        return self._tried(command, lambda _: True) is not None

    def holds(self, reference: str) -> bool | None:
        if REFERENCE.fullmatch(reference) is None:
            return None
        said = self._said(["scripts/fetch_published.py", "holds", digest_of(reference)])
        return {"yes": True, "no": False}.get(said or "")

    def _left(self) -> float:
        """The seconds a transfer started now may take."""
        return self._limit if self._until is None else min(self._limit, self._until - time.time())

    def _tried(self, command: Sequence[str], believed: Callable[[str], bool]) -> str | None:
        """What the script said that can be believed, asked again after a pause if it did not."""
        for attempt in range(self._attempts):
            if attempt:
                if self._left() <= self._pause:
                    return None
                time.sleep(self._pause)
            said = self._said(command)
            if said is not None and believed(said):
                return said
        return None

    def _said(self, command: Sequence[str]) -> str | None:
        """What the script printed, if it ended well within the limit."""
        limit = self._left()
        if limit <= 0:
            return None
        try:
            process = started([*self._python, *command], out=subprocess.PIPE, log=subprocess.PIPE)
        except OSError:
            return None
        try:
            said, why = process.communicate(timeout=limit)
        except subprocess.TimeoutExpired:
            ended(process)
            say(f"{command[0]} did not finish in {limit:.0f} s")
            return None
        if process.returncode != 0:
            say(f"{command[0]} failed: {(why.strip().splitlines() or ['no word'])[-1]}")
            return None
        return said.strip()


@dataclass(frozen=True, kw_only=True)
class Published:
    """Where a piece's product is and what it is.

    Attributes:
        reference: The archive's key and checksum.
        command: The piece's command, as ``Piece.command`` had it when the product was made.
        made_from: The reference of each needed piece's product when this one was made.
    """

    reference: str
    command: str
    made_from: Mapping[str, str]


def published(events: Sequence[Line]) -> dict[str, Published]:
    """Each piece's product: its last published, unless the piece started again or was withdrawn."""
    held: dict[str, Published] = {}
    for event in events:
        label = str(event["label"])
        if event["event"] == "published":
            made_from = event.get("made_from", {})
            held[label] = Published(
                reference=str(event["reference"]),
                command=str(event.get("command", "")),
                made_from=dict(made_from) if isinstance(made_from, dict) else {},
            )
        elif event["event"] in ("started", "withdrawn"):
            held.pop(label, None)
    return held


def current(pieces: Mapping[str, Piece], held: Mapping[str, Published]) -> set[str]:
    """The pieces published as planned, made from the needed pieces' current products."""
    known: dict[str, bool] = {}

    def stands(label: str) -> bool:
        if label not in known:
            mine = held.get(label)
            known[label] = (
                mine is not None
                and mine.command == pieces[label].command
                and all(
                    stands(need) and mine.made_from.get(need) == held[need].reference
                    for need in pieces[label].needs
                )
            )
        return known[label]

    return {label for label in pieces if stands(label)}


class Ledger:
    """What happened to each piece, a line as it happens, kept in memory and on the disk.

    The file is the copy that outlives the process. A last line cut short by a machine taken
    away as it was written is no line: the file is written again without it before anything is
    added, so that no later line is joined to what was left of it.
    """

    def __init__(
        self,
        path: Path,
        clock: Callable[[], datetime],
        *,
        attempts: int = 3,
        pause: float = 5.0,
    ) -> None:
        self._path = path
        self._clock = clock
        self._attempts = attempts
        self._pause = pause
        self._lock = threading.Lock()
        text = path.read_text() if path.exists() else ""
        self._events = self._read(text, path)
        if text != self._text(self._events):
            self._rewritten(self._events)

    @staticmethod
    def _text(lines: Sequence[Line]) -> str:
        return "".join(json.dumps(line) + "\n" for line in lines)

    @staticmethod
    def _read(text: str, path: Path) -> list[Line]:
        """The lines of a ledger's text, a last one cut short left out.

        Raises:
            SystemExit: If a line before the last is no event: the file is not a ledger.
        """
        lines = [line for line in text.splitlines() if line.strip()]
        events: list[Line] = []
        for at, line in enumerate(lines):
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError as error:
                if at < len(lines) - 1:
                    raise SystemExit(f"{path} is no ledger: line {at + 1}") from error
        return events

    def events(self) -> list[Line]:
        with self._lock:
            return list(self._events)

    def record(self, label: str, event: str, **fields: object) -> None:
        """Add a line; a disk that refuses it is asked again before the error is raised.

        Raises:
            OSError: If the line could not be written.
        """
        line: Line = {"label": label, "event": event, "at": self._clock().isoformat(), **fields}
        with self._lock:
            self._added([line])

    def continue_from(self, other: Path, source: str) -> None:
        """Start from another run's ledger, each of its lines marked with where it came from.

        Raises:
            SystemExit: If that ledger is not there, or this one already holds lines that did not
                come from it.
        """
        with self._lock:
            if self._events:
                if self._events[0].get("continues") != source:
                    raise SystemExit(f"{self._path} holds another run: go on in an empty directory")
                return
            if not other.exists():
                raise SystemExit(f"{other} is not there: the archive named holds no ledger")
            earlier = self._read(other.read_text(), other)
            self._added([{**line, "continues": source} for line in earlier])

    def _added(self, lines: Sequence[Line]) -> None:
        """Append the lines; after a refusal, write the whole file again with them."""
        for attempt in range(self._attempts):
            try:
                if attempt == 0:
                    with self._path.open("a") as ledger:
                        ledger.write(self._text(lines))
                else:
                    # A refused write may have left part of a line: none is added after it.
                    self._rewritten([*self._events, *lines])
                break
            except OSError:
                if attempt == self._attempts - 1:
                    raise
                time.sleep(self._pause)
        self._events.extend(lines)

    def _rewritten(self, lines: Sequence[Line]) -> None:
        aside = self._path.with_name(self._path.name + ".part")
        aside.write_text(self._text(lines))
        aside.replace(self._path)


@dataclass(frozen=True, kw_only=True)
class Machine:
    """Where a run works and how wide.

    Attributes:
        command: What runs a piece, before its kind and arguments.
        device: What a piece is told to compute on.
        inputs: The directory the inputs were unpacked in.
        out: The products' directory, on the machine's own disk.
        work: The directory of the ledger and the logs, which outlives the machine if any does.
        workers: Pieces run at once.
        cards: The cards the workers are dealt over, or 0 to leave every piece all it sees.
        exclude: Patterns of files a product's archive leaves out.
        claim_until: The time after which no piece is started, or nothing.
        stop_at: The time a running piece is stopped at, or nothing.
        poll: The seconds between two looks at a running piece's product for points it kept.
    """

    command: tuple[str, ...]
    device: str
    inputs: Path
    out: Path
    work: Path
    workers: int
    cards: int
    exclude: tuple[str, ...]
    claim_until: float | None = None
    stop_at: float | None = None
    poll: float = 60.0


class Run:
    """A run's stages on one machine, against a ledger and a store.

    ``quick`` is the store as it is asked for what is small and may be skipped, the ledger's own
    copy; with none, no copy is kept.
    """

    def __init__(
        self,
        stages: Sequence[Sequence[Piece]],
        *,
        ledger: Ledger,
        store: Store,
        machine: Machine,
        quick: Store | None = None,
    ) -> None:
        self._stages = [tuple(stage) for stage in stages]
        self._pieces = {piece.label: piece for stage in self._stages for piece in stage}
        self._ledger = ledger
        self._store = store
        self._quick = quick
        self._machine = machine
        self._lock = threading.Lock()
        self._keeping = threading.Lock()
        self._stopping = threading.Event()
        self._running: dict[str, subprocess.Popen[str]] = {}
        self._unpublished: dict[str, dict[str, str]] = {}
        self._held_open: tuple[int, ...] = ()
        # The pieces whose process this run started: only their marks are of their command.
        self._ran: set[str] = set()

    def __call__(self) -> bool:
        """Lay the needed products, run each stage, and say whether every piece is current.

        Raises:
            SystemExit: If another run, or a piece one left behind, is at work in the products'
                directory.
        """
        self._machine.out.mkdir(parents=True, exist_ok=True)
        (self._machine.work / "logs").mkdir(parents=True, exist_ok=True)
        with (self._machine.out / ".running").open("w") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as error:
                raise SystemExit(f"another run is at work in {self._machine.out}") from error
            # Each piece keeps the lock's file open: one that outlives this run holds the lock.
            self._held_open = (lock.fileno(),)
            self.lay()
            for stage in self._stages:
                if not self._stopping.is_set():
                    self._stage(stage)
            self._progress()
        return self.left() == []

    def stop(self) -> None:
        """Start no further piece and end those running, each with all it started."""
        self._stopping.set()
        with self._lock:
            running = list(self._running.values())
        for process in running:
            ended(process)

    def left(self) -> list[str]:
        """The pieces not current, in the order of the stages."""
        _, fine = self._standing()
        return [label for label in self._pieces if label not in fine]

    def _standing(self) -> tuple[dict[str, Published], set[str]]:
        """Each piece's product by the ledger, and the pieces that are current."""
        held = published(self._ledger.events())
        return held, current(self._pieces, held)

    def lay(self) -> None:
        """Have on the disk every current product a piece still to run needs.

        One the store no longer holds is withdrawn, which makes its piece one still to run, and
        the products that piece needs are looked at in turn.
        """
        while True:
            held, fine = self._standing()
            wanted = [
                need
                for label, piece in self._pieces.items()
                if label not in fine
                for need in piece.needs
                if need in fine and not self._on_disk(need, held[need].reference)
            ]
            withdrawn = False
            for need in dict.fromkeys(wanted):
                reference = held[need].reference
                if self._fetched(self._pieces[need], reference):
                    continue
                if self._store.holds(reference) is False:
                    self._ledger.record(need, "withdrawn", why="the store no longer holds it")
                    withdrawn = True
                else:
                    self._ledger.record(need, "unfetched", reference=reference)
            if not withdrawn:
                return

    def _stage(self, stage: Sequence[Piece]) -> None:
        held, fine = self._standing()
        ready: SimpleQueue[Piece] = SimpleQueue()
        for piece in stage:
            if piece.label in fine:
                continue
            waiting = [
                need
                for need in piece.needs
                if need not in fine or not self._on_disk(need, held[need].reference)
            ]
            if waiting:
                self._ledger.record(piece.label, "held", waiting_on=waiting)
            else:
                ready.put(piece)
        self._progress()
        workers = [
            threading.Thread(target=self._work, args=(ready, slot))
            for slot in range(self._machine.workers)
        ]
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join()
        # What the store or the ledger refused while it was away is offered once more before the
        # next stage looks for it.
        with self._lock:
            refused = list(self._unpublished.items())
        for label, made_from in refused:
            piece = self._pieces[label]
            again = self._store.put(self._machine.out, [piece.product], self._machine.exclude)
            self._published(piece, made_from, again)
        # So too each point a piece run here and not ended well marked and the store did not take.
        _, fine = self._standing()
        with self._lock:
            ran = set(self._ran)
        for piece in stage:
            if piece.label in ran and piece.label not in fine:
                self._kept_or_said(piece)

    def _work(self, ready: SimpleQueue[Piece], slot: int) -> None:
        while not self._stopping.is_set():
            try:
                piece = ready.get_nowait()
            except Empty:
                return
            until = self._machine.claim_until
            try:
                if until is not None and time.time() >= until:
                    self._ledger.record(piece.label, "unclaimed", why="past the session's cutoff")
                else:
                    self._piece(piece, slot)
            except Exception:
                # A piece that could not be recorded ends no worker: the others are still owed.
                say(f"[{piece.label}] not recorded: {traceback.format_exc()}")
            self._progress()

    def _piece(self, piece: Piece, slot: int) -> None:
        machine = self._machine
        events = self._ledger.events()
        held = published(events)
        made_from = {need: held[need].reference for need in piece.needs}
        before = [e["command"] for e in events if e["label"] == piece.label and "command" in e]
        if before and before[-1] != piece.command:
            # What is on the disk under this name is another piece's: the process would read
            # it as its own, or refuse to write over it.
            self._cleared(piece)
        laid = self._laid(piece)
        self._ledger.record(piece.label, "started", command=piece.command, resumed_from=laid)
        with self._lock:
            self._ran.add(piece.label)
        self._progress()
        environment = {k: v for k, v in os.environ.items() if not k.startswith(STORE_PREFIX)}
        if machine.cards:
            environment["CUDA_VISIBLE_DEVICES"] = str(slot % machine.cards)
        command = [
            *machine.command,
            piece.kind,
            *piece.filled(inputs=machine.inputs, out=machine.out),
            "--device",
            machine.device,
        ]
        begun = time.monotonic()
        logs = machine.work / "logs"
        with (
            (logs / f"{piece.label}.out").open("w") as out,
            (logs / f"{piece.label}.log").open("w") as log,
        ):
            status = self._status(piece, command, environment, out, log)
        seconds = round(time.monotonic() - begun)
        if status != 0:
            # What it kept before it ended is the way on: the last points too.
            self._kept_or_said(piece)
            say(f"[{piece.label}] exit {status} in {seconds} s")
            self._ledger.record(piece.label, "ended", status=status, seconds=seconds)
            return
        # To the store before anything is said or written: neither a reader gone nor a disk
        # that refuses a line loses the product, and what is owed is offered again.
        reference = self._store.put(machine.out, [piece.product], machine.exclude)
        with self._lock:
            self._unpublished[piece.label] = made_from
        say(f"[{piece.label}] exit 0 in {seconds} s")
        self._ledger.record(piece.label, "ended", status=status, seconds=seconds)
        self._published(piece, made_from, reference)

    def _published(self, piece: Piece, made_from: Mapping[str, str], reference: str | None) -> None:
        """Record what came of giving the product to the store, and keep the ledger there too."""
        if reference is None:
            say(f"[{piece.label}] not published")
            self._ledger.record(piece.label, "unpublished", why="it did not reach the store")
            return
        say(f"[{piece.label}] published {reference}")
        self._marked(piece.label, reference)
        self._ledger.record(
            piece.label,
            "published",
            reference=reference,
            command=piece.command,
            made_from=dict(made_from),
        )
        with self._lock:
            self._unpublished.pop(piece.label, None)
        self._ledger_kept()

    def _ledger_kept(self) -> None:
        """Put the ledger's copy in the store: where the work directory dies, it is the way on."""
        if self._quick is None:
            return
        with self._keeping:
            kept = self._quick.put(self._machine.work, ["ledger.jsonl"], ())
        if kept is not None:
            say(f"the ledger so far: {kept}")

    def _status(
        self,
        piece: Piece,
        command: Sequence[str],
        environment: Mapping[str, str],
        out: IO[str],
        log: IO[str],
    ) -> int:
        """The process's status; while it runs, a watcher of its own keeps what it marks.

        The watcher's transfers never hold the process past its stop: it is ended at the time
        set, and the watcher is waited for after, within the store's own limit.
        """
        stop_at = self._machine.stop_at
        left = None if stop_at is None else max(stop_at - time.time(), 1.0)
        process = started(
            command, environment=environment, out=out, log=log, keeping=self._held_open
        )
        with self._lock:
            self._running[piece.label] = process
        over = threading.Event()
        watcher = threading.Thread(target=self._watched, args=(piece, over), daemon=True)
        watcher.start()
        try:
            # A stop asked for while the process was being started did not see it yet.
            if self._stopping.is_set():
                ended(process)
            return process.wait(timeout=left)
        except subprocess.TimeoutExpired:
            return STOPPED
        finally:
            ended(process)
            over.set()
            watcher.join()
            with self._lock:
                del self._running[piece.label]

    def _watched(self, piece: Piece, over: threading.Event) -> None:
        """Look for the piece's new points every ``poll`` seconds until its process is over."""
        while not over.wait(self._machine.poll):
            self._kept_or_said(piece)

    def _kept_or_said(self, piece: Piece) -> None:
        """Keep the piece's new points; a ledger the disk refused leaves them to the next look.

        Nothing of keeping a point may end the process that marked it.
        """
        try:
            self._kept(piece)
        except OSError as error:
            say(f"[{piece.label}] points not recorded, looked for again: {error}")

    def _kept(self, piece: Piece) -> None:
        """Keep in the store each point the piece marked that is not kept yet, oldest first.

        The archive of a point holds every file of its paths: the whole state a process goes on
        from, which a product's own archive leaves out. One the store did not take is offered at
        the next look.
        """
        product = self._machine.out / piece.product
        found, broken = marks(product)
        for path in broken:
            say(f"[{piece.label}] {path.relative_to(self._machine.out)} is no mark")
        done = {
            (str(e.get("lineage")), e.get("step"))
            for e in self._ledger.events()
            if e["label"] == piece.label
            and e["event"] == "kept"
            and e.get("command") == piece.command
        }
        any_kept = False
        for mark in found:
            if (mark.lineage, mark.step) in done:
                continue
            paths = [f"{piece.product}/{path}" for path in mark.keep]
            reference = self._store.put(self._machine.out, paths, ())
            if reference is None:
                say(f"[{piece.label}] point {mark.step} not kept: offered again at the next look")
                break
            say(f"[{piece.label}] kept point {mark.step}: {reference}")
            any_kept = True
            self._ledger.record(
                piece.label,
                "kept",
                command=piece.command,
                lineage=mark.lineage,
                step=mark.step,
                reference=reference,
                keep=list(mark.keep),
                needs=list(mark.needs),
            )
        if any_kept:
            self._ledger_kept()

    def _laid(self, piece: Piece) -> int | None:
        """Lay the points the piece goes on from in its product's place; the step, or nothing.

        Points of the last line on the disk already, as far as the store's, are left as they lie;
        otherwise every point of the line is fetched, oldest first, into a cleared place. A
        point the store no longer gives, or a line that does not hold all its last point needs,
        lays nothing: the piece starts afresh, and the ledger says why.
        """
        points = lineage(self._ledger.events(), piece.label, piece.command)
        if not points:
            return None
        last = points[-1]
        product = self._machine.out / piece.product
        mine, _ = marks(product)
        on_disk = any(m.lineage == last.lineage and m.step >= last.step for m in mine)
        if on_disk and all((product / path).exists() for path in last.needs):
            return max(m.step for m in mine if m.lineage == last.lineage)
        why: str | None = None
        aside = self._machine.out / ".fetching" / piece.label
        self._cleared(piece)
        try:
            for point in points:
                shutil.rmtree(aside, ignore_errors=True)
                if not self._store.fetch(point.reference, aside):
                    why = f"the store gave no point {point.step}"
                    break
                for path in point.keep:
                    self._moved(aside / piece.product / path, product / path)
        finally:
            shutil.rmtree(aside, ignore_errors=True)
        if why is None and not all((product / path).exists() for path in last.needs):
            why = "the points laid do not hold all the last one needs"
        if why is not None:
            self._cleared(piece)
            self._ledger.record(piece.label, "unlaid", why=why)
            say(f"[{piece.label}] starts afresh: {why}")
            return None
        say(f"[{piece.label}] goes on from point {last.step}")
        return last.step

    @staticmethod
    def _moved(source: Path, place: Path) -> None:
        """Put what was fetched in its place, over what a former point put there.

        A path the archive did not hold is left out; the line's needs, checked after, say so.
        """
        if not source.exists():
            return
        place.parent.mkdir(parents=True, exist_ok=True)
        if place.is_dir():
            shutil.rmtree(place)
        source.replace(place)

    def _fetched(self, piece: Piece, reference: str) -> bool:
        """Whether the product now lies whole in its place: unpacked aside, then moved."""
        aside = self._machine.out / ".fetching" / piece.label
        shutil.rmtree(aside, ignore_errors=True)
        try:
            if not self._store.fetch(reference, aside) or not (aside / piece.product).exists():
                return False
            self._cleared(piece)
            place = self._machine.out / piece.product
            place.parent.mkdir(parents=True, exist_ok=True)
            (aside / piece.product).rename(place)
        finally:
            shutil.rmtree(aside, ignore_errors=True)
        self._marked(piece.label, reference)
        return True

    def _cleared(self, piece: Piece) -> None:
        """Leave nothing at the piece's product's place, nor word of which archive was there."""
        place = self._machine.out / piece.product
        if place.is_dir():
            shutil.rmtree(place)
        else:
            place.unlink(missing_ok=True)
        self._mark(piece.label).unlink(missing_ok=True)

    def _mark(self, label: str) -> Path:
        """The file that says which archive the product on the disk is."""
        return self._machine.out / ".published" / label

    def _marked(self, label: str, reference: str) -> None:
        self._mark(label).parent.mkdir(parents=True, exist_ok=True)
        self._mark(label).write_text(reference + "\n")

    def _on_disk(self, label: str, reference: str) -> bool:
        mark = self._mark(label)
        place = self._machine.out / self._pieces[label].product
        return place.exists() and mark.exists() and mark.read_text().strip() == reference

    def standing(self) -> list[dict[str, object]]:
        """Each piece with where it stands and what its last run took."""
        events = self._ledger.events()
        held = published(events)
        fine = current(self._pieces, held)
        # A point kept says only that the process ran: a piece stands where its other lines put it.
        last = {str(event["label"]): event for event in events if event["event"] != "kept"}
        took = {str(event["label"]): event for event in events if event["event"] == "ended"}
        rows: list[dict[str, object]] = []
        for label in self._pieces:
            if label in fine:
                stands = "published"
            elif label in held:
                stands = "published, but not as the plan and the products now are"
            else:
                stands = _unpublished(last.get(label, {}))
            rows.append(
                {
                    "label": label,
                    "stands": stands,
                    "seconds": took.get(label, {}).get("seconds"),
                    "reference": held[label].reference if label in held else None,
                }
            )
        return rows

    def table(self) -> list[str]:
        """Where the run stands, for whoever looks in: a count, then a line a piece."""
        rows = self.standing()
        done = sum(row["stands"] == "published" for row in rows)
        running = sum(row["stands"] == "running" for row in rows)
        return [
            f"{done} of {len(rows)} pieces published, {running} running",
            *(
                f"{row['label']}  {row['stands']}"
                + (f"  {row['seconds']} s" if row["seconds"] is not None else "")
                for row in rows
            ),
        ]

    def record(self, *, kept_days: int, **about: str) -> dict[str, object]:
        """The run as it stands, for whoever reads it back: each piece and what is left.

        ``products_kept_until`` is the day the store's rule first expires a current product,
        ``kept_days`` after the oldest was put there, or nothing while none is;
        ``progress_kept_until`` the same of the points a piece not current would go on from.
        """
        events = self._ledger.events()
        fine = current(self._pieces, published(events))
        put = [
            datetime.fromisoformat(str(event["at"]))
            for event in events
            if event["event"] == "published" and event["label"] in fine
        ]
        until = (min(put) + timedelta(days=kept_days)).date().isoformat() if put else None
        ways = {
            (label, point.reference)
            for label, piece in self._pieces.items()
            if label not in fine
            for point in lineage(events, label, piece.command)
        }
        kept = [
            datetime.fromisoformat(str(event["at"]))
            for event in events
            if event["event"] == "kept" and (event["label"], event.get("reference")) in ways
        ]
        progress = (min(kept) + timedelta(days=kept_days)).date().isoformat() if kept else None
        return {
            **about,
            "products_kept_until": until,
            "progress_kept_until": progress,
            "pieces": self.standing(),
            "left": self.left(),
        }

    def _progress(self) -> None:
        text = "\n".join(self.table()) + "\n"
        try:
            with self._lock:
                aside = self._machine.work / "progress.txt.part"
                aside.write_text(text)
                aside.replace(self._machine.work / "progress.txt")
        except OSError:
            # A table for whoever looks in: the ledger is the record, and the run goes on.
            return


def _unpublished(line: Mapping[str, object]) -> str:
    """Where a piece that is not published stands, by its last line."""
    event = str(line.get("event", ""))
    if event == "ended":
        return f"failed with {line.get('status')}"
    if event == "held":
        waiting = line.get("waiting_on")
        names = ", ".join(map(str, waiting)) if isinstance(waiting, list) else ""
        return f"waiting on {names}"
    return {
        "": "not reached",
        "started": "running",
        "unpublished": "not published",
        "unfetched": "not fetched",
        "withdrawn": "gone from the store",
        "unclaimed": "not started: past the cutoff",
    }.get(event, event)


def main(argv: Sequence[str] | None = None) -> None:  # pragma: no cover - a machine's processes
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--name", required=True)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--platform", required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument(
        "--archives", nargs="+", required=True, help="the digests of the archives laid as inputs"
    )
    parser.add_argument("--stage", type=Path, action="append", required=True)
    parser.add_argument("--command", required=True, help="what runs a piece, as one string")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--cards", type=int, default=0)
    parser.add_argument("--exclude", nargs="*", default=[])
    parser.add_argument("--limit", type=float, default=2400, help="seconds a transfer may take")
    parser.add_argument("--claim-until", type=float)
    parser.add_argument("--stop-at", type=float)
    parser.add_argument("--continues", nargs=2, metavar=("LEDGER", "ARCHIVE"))
    parser.add_argument("--kept-days", type=int, required=True, help="the store's rule")
    parser.add_argument(
        "--poll", type=float, default=60.0, help="seconds between looks for points a piece kept"
    )
    a = parser.parse_args(argv)
    stages: list[tuple[Piece, ...]] = []
    for path in a.stage:
        earlier = [piece for stage in stages for piece in stage]
        stages.append(pieces_of(path.read_text(), earlier, inputs=a.inputs))
    a.work.mkdir(parents=True, exist_ok=True)
    ledger = Ledger(a.work / "ledger.jsonl", lambda: datetime.now(UTC))
    if a.continues:
        ledger.continue_from(Path(a.continues[0]), a.continues[1])
    machine = Machine(
        command=tuple(shlex.split(a.command)),
        device=a.device,
        inputs=a.inputs,
        out=a.out,
        work=a.work,
        workers=a.workers,
        cards=a.cards,
        exclude=tuple(a.exclude),
        claim_until=a.claim_until,
        stop_at=a.stop_at,
        poll=a.poll,
    )
    until = None if a.stop_at is None else a.stop_at + AFTER_THE_STOP
    run = Run(
        stages,
        ledger=ledger,
        store=ScriptStore(["python"], limit=a.limit, until=until),
        quick=ScriptStore(["python"], limit=min(a.limit, QUICKLY), attempts=1, until=until),
        machine=machine,
    )
    # The handler runs between two steps of the main thread, which may hold a lock the stop
    # needs: the stop is another thread's.
    for asked in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(asked, lambda *_: threading.Thread(target=run.stop).start())
    begun = datetime.now(UTC)
    done = run()
    record = run.record(
        kept_days=a.kept_days,
        name=a.name,
        commit=a.commit,
        platform=a.platform,
        archives=" ".join(a.archives),
        started=begun.isoformat(),
        ended=datetime.now(UTC).isoformat(),
    )
    (a.work / "run.json").write_text(json.dumps(record, indent=2) + "\n")
    say("=== the run")
    say("\n".join(run.table()))
    say("=== not published: " + (" ".join(run.left()) or "none"))
    until_day = record["products_kept_until"]
    if until_day is not None:
        say(f"by its rule the store keeps the products until {until_day}")
        if str(until_day) < datetime.now(UTC).date().isoformat():
            say("that day is past: what the ledger calls published may be gone from the store")
    progress_day = record["progress_kept_until"]
    if progress_day is not None:
        say(f"by its rule the store keeps the points pieces would go on from until {progress_day}")
    sys.exit(0 if done else 1)


if __name__ == "__main__":  # pragma: no cover
    main()
