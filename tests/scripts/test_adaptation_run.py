"""A run's pieces: what each makes and needs, and that only what the store holds counts as done."""

import fcntl
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Sequence
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from emblema.shared.adapters.storage.local_directory import LocalDirectoryArtifactStore
from emblema.shared.kernel.artifacts import ArtifactRef
from emblema.shared.kernel.checksums import Checksum
from emblema.shared.kernel.retention import Retention
from scripts import adaptation_run
from scripts.adaptation_pieces import Piece, pieces_of
from scripts.adaptation_run import (
    STOPPED,
    Ledger,
    Machine,
    Published,
    Run,
    ScriptStore,
    current,
    digest_of,
    ended,
    published,
    say,
    started,
)
from scripts.fetch_published import fetch_archive, fetch_run
from scripts.put_archive import archived, files_of

FITS = """
f1 fit --hourly @IN@/h --seed 1 --out @OUT@/fits/f1
f2 fit --hourly @IN@/h --seed 2 --out @OUT@/fits/f2
"""
ANSWERS = """
a1 answer --fits @OUT@/fits/f1 @OUT@/fits/f2 --out @OUT@/answers/a1.csv
a2 answer --fits @OUT@/fits/f2 --out @OUT@/answers/a2.csv
"""
# Fits that read inputs of their own, and an answer of cells laid only after them.
FITS_APART = """
f1 fit --hourly @IN@/h --seed 1 --out @OUT@/fits/f1
f2 fit --hourly @IN@/g --seed 2 --out @OUT@/fits/f2
"""
ANSWERS_LATER = """
a1 answer --cells @IN@/cells/c.csv --fits @OUT@/fits/f1 @OUT@/fits/f2 --out @OUT@/answers/a1.csv
"""
# A piece's process: a fit writes its record, its adapters and its weights; an answer reads each
# fit's record and writes what it read. Every call is recorded, with what the process could see.
STAND_IN = """
import json, os, sys, time
kind, arguments = sys.argv[1], sys.argv[2:]
out = arguments[arguments.index("--out") + 1]
label = os.path.basename(out).removesuffix(".csv")
seen = {k: v for k, v in os.environ.items() if k.startswith(("EMBLEMA_", "CUDA_VISIBLE"))}
with open(os.environ["CALLS"], "a") as calls:
    calls.write(json.dumps({"label": label, "arguments": arguments, "seen": seen}) + "\\n")
if os.environ.get("WITH_A_CHILD"):
    import subprocess
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    open(os.environ["CALLS"] + ".child", "w").write(str(child.pid))
time.sleep(float(os.environ.get("SLOW", "0")))
if label in os.environ.get("FAILING", "").split():
    sys.exit(3)
if kind == "fit":
    made = label + " generation " + os.environ.get("GENERATION", "1")
    if os.path.exists(out + "/fit.json") and open(out + "/fit.json").read() != made:
        sys.exit("holds another fit")
    os.makedirs(out, exist_ok=True)
    open(out + "/fit.json", "w").write(made)
    points = int(os.environ.get("POINTS", "0"))
    if points:
        # A fit that marks a point at each step, goes on from the latest laid, and may die.
        import shutil, uuid
        from pathlib import Path
        sys.path.insert(0, os.environ["REPO"])
        from scripts.adaptation_kept import Mark, marks
        found, _ = marks(Path(out))
        if os.environ.get("FRESH"):
            for old in Path(out).glob("checkpoint-*"):
                shutil.rmtree(old)
            found = []
        last = max(found, key=lambda m: m.step, default=None)
        line = last.lineage if last else uuid.uuid4().hex
        with open(os.environ["CALLS"] + ".resumed", "a") as resumed:
            resumed.write(f"{label} {last.step if last else 0}\\n")
        dies = dict(pair.split(":") for pair in os.environ.get("DIE_AFTER", "").split())
        for step in range((last.step if last else 0) + 1, points + 1):
            point = Path(out) / f"checkpoint-{step}"
            point.mkdir(exist_ok=True)
            (point / "adapter_model.safetensors").write_text(f"adapters of {made} at {step}")
            (point / "optimizer.pt").write_text("its whole state")
            (point / "model.safetensors").write_text("x" * 1000)
            needs = ("fit.json", *(f"checkpoint-{s}" for s in range(1, step + 1)))
            Mark(lineage=line, step=step, keep=("fit.json", point.name), needs=needs).write(point)
            if os.environ.get("BROKEN_MARK") and step == 1:
                os.makedirs(out + "/checkpoint-0", exist_ok=True)
                open(out + "/checkpoint-0/kept.json", "w").write("{")
            time.sleep(float(os.environ.get("POINT_SLEEP", "0")))
            if dies.get(label) == str(step):
                os._exit(9)
    os.makedirs(out + "/checkpoint", exist_ok=True)
    open(out + "/checkpoint/adapter_model.safetensors", "w").write("adapters of " + made)
    open(out + "/checkpoint/model.safetensors", "w").write("x" * 1000)
    if label in os.environ.get("FAILING_LATE", "").split():
        sys.exit(4)
else:
    fits = arguments[arguments.index("--fits") + 1 : arguments.index("--out")]
    read = [open(fit + "/fit.json").read() for fit in fits]
    if "--cells" in arguments:
        read.append(open(arguments[arguments.index("--cells") + 1]).read())
    os.makedirs(os.path.dirname(out), exist_ok=True)
    open(out, "w").write("; ".join(read))
"""


class DirectoryStore:
    """The store on a directory, through the same archive the scripts write and unpack."""

    def __init__(self, root: Path) -> None:
        self._root = root
        self._store = LocalDirectoryArtifactStore(root)
        self._lock = threading.Lock()
        self.refused: set[str] = set()
        self.refused_once: set[str] = set()
        self.down = False
        self.cut_short = False
        self.slow = 0.0
        self.fetched: list[str] = []
        self.put_paths: list[str] = []

    def put(self, root: Path, paths: Sequence[str], exclude: Sequence[str]) -> str | None:
        time.sleep(self.slow)
        path = " ".join(paths)
        with self._lock:
            self.put_paths.append(path)
        if path in self.refused_once:
            self.refused_once.discard(path)
            return None
        if self.down or path in self.refused or not all((root / p).exists() for p in paths):
            return None
        ref = self._store.put(
            archived(root, files_of(root, list(paths), exclude)), Retention.TRANSIENT
        )
        return f"{ref.key} {ref.checksum}"

    def fetch(self, reference: str, destination: Path) -> bool:
        if self.down or not self.holds(reference):
            return False
        self.fetched.append(reference)
        fetch_archive(self._store, digest_of(reference), destination)
        if self.cut_short:
            # As a transfer killed while it unpacked leaves it: some files, not all.
            for path in sorted(p for p in destination.rglob("*") if p.is_file())[1:]:
                path.unlink()
            return False
        return True

    def holds(self, reference: str) -> bool | None:
        if self.down:
            return None
        digest = digest_of(reference)
        ref = ArtifactRef(f"transient/sha256/{digest}", Checksum.parse(f"sha256:{digest}"))
        return self._store.exists(ref)

    def forget(self, reference: str) -> None:
        (self._root / reference.split()[0]).unlink()

    def files(self, reference: str, into: Path) -> list[str]:
        fetch_archive(self._store, digest_of(reference), into)
        return sorted(str(p.relative_to(into)) for p in into.rglob("*") if p.is_file())


class Bench:
    """One run's directories, store and stand-in process, and machines to run it on."""

    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.root = tmp_path
        self.store = DirectoryStore(tmp_path / "store")
        self.work = tmp_path / "work"
        self.calls = tmp_path / "calls.txt"
        self.inputs = tmp_path / "in"
        (tmp_path / "stand_in.py").write_text(STAND_IN)
        monkeypatch.setenv("CALLS", str(self.calls))
        monkeypatch.setenv("REPO", str(Path(__file__).resolve().parents[2]))
        self._monkeypatch = monkeypatch
        fits = pieces_of(FITS)
        self.stages: tuple[tuple[Piece, ...], ...] = (fits, pieces_of(ANSWERS, fits))
        self.clock = datetime(2026, 1, 1, tzinfo=UTC)
        self.poll = 0.05

    def ledger(self) -> Ledger:
        self.work.mkdir(exist_ok=True)
        return Ledger(self.work / "ledger.jsonl", lambda: self.clock)

    def run(
        self,
        machine: str = "one",
        *,
        workers: int = 2,
        cards: int = 0,
        claim_until: float | None = None,
        stop_at: float | None = None,
    ) -> Run:
        made = Machine(
            command=(sys.executable, str(self.root / "stand_in.py")),
            device="cpu",
            inputs=self.inputs,
            out=self.root / machine / "out",
            work=self.work,
            workers=workers,
            cards=cards,
            exclude=("*/model.safetensors",),
            claim_until=claim_until,
            stop_at=stop_at,
            poll=self.poll,
        )
        return Run(
            self.stages, ledger=self.ledger(), store=self.store, quick=self.store, machine=made
        )

    def ran(self, **environment: str) -> list[str]:
        """Run on the first machine; the labels whose processes were started, sorted."""
        return self.ran_on("one", **environment)

    def ran_on(self, machine: str, **environment: str) -> list[str]:
        for name, value in environment.items():
            self._monkeypatch.setenv(name, value)
        self.calls.unlink(missing_ok=True)
        self.run(machine)()
        for name in environment:
            self._monkeypatch.delenv(name)
        return sorted(call["label"] for call in self.called())

    def called(self) -> list[dict[str, Any]]:  # Any: the stand-in's own record, read from JSON
        if not self.calls.exists():
            return []
        return [json.loads(line) for line in self.calls.read_text().splitlines()]

    def resumed(self, label: str) -> list[int]:
        """Each of the fit's processes' word of the point it went on from, 0 afresh, in order."""
        said = Path(str(self.calls) + ".resumed")
        lines = said.read_text().splitlines() if said.exists() else []
        return [int(step) for name, step in (line.split() for line in lines) if name == label]

    def events(self, label: str, event: str) -> list[dict[str, object]]:
        return [e for e in self.ledger().events() if e["label"] == label and e["event"] == event]

    def reference(self, label: str) -> str:
        return published(self.ledger().events())[label].reference

    def stands(self, machine: str = "one") -> dict[str, object]:
        return {str(row["label"]): row["stands"] for row in self.run(machine).standing()}


@pytest.fixture
def bench(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Bench:
    return Bench(tmp_path, monkeypatch)


def test_a_piece_makes_what_it_names_and_needs_the_pieces_whose_products_it_reads() -> None:
    fits = pieces_of(FITS)
    # Wrapped as the cell writes it: a line's end escaped.
    wrapped = ANSWERS.replace(
        " @OUT@/fits/f2 --out @OUT@/answers/a1", " \\\n@OUT@/fits/f2 \\\n--out @OUT@/answers/a1"
    )

    answers = pieces_of(wrapped, fits)

    assert [(p.label, p.kind, p.product, p.needs) for p in (*fits, *answers)] == [
        ("f1", "fit", "fits/f1", ()),
        ("f2", "fit", "fits/f2", ()),
        ("a1", "answer", "answers/a1.csv", ("f1", "f2")),
        ("a2", "answer", "answers/a2.csv", ("f2",)),
    ]
    assert answers[0].filled(inputs=Path("/in"), out=Path("/out"))[:3] == [
        "--fits",
        "/out/fits/f1",
        "/out/fits/f2",
    ]
    assert fits[0].filled(inputs=Path("/in"), out=Path("/out"))[1] == "/in/h"


@pytest.mark.parametrize(
    ("line", "said"),
    [
        ("f/1 fit --out @OUT@/fits/x", "plain and named once"),
        ("f1 fit --out @OUT@/fits/x", "plain and named once"),
        (".. fit --out @OUT@/fits/x", "plain and named once"),
        ("-f fit --out @OUT@/fits/x", "plain and named once"),
        ("f3", "names no command"),
        ("f3 fit --out '@OUT@/fits/f3'", "no quote, no shell"),
        ("f3 fit --out @F@/fits/f3", "products go under @OUT@"),
        ("f3 fit --hourly @W@/h --out @OUT@/fits/f3", "products go under @OUT@"),
        ("f3 fit --seed 3", "names its product once"),
        ("f3 fit --out @OUT@/fits/f3 --out @OUT@/fits/f4", "names its product once"),
        ("f3 fit --seed 3 --out", "names its product once"),
        ("f3 fit --out /tmp/fits/f3", "not a path under @OUT@"),
        ("f3 fit --out @OUT@", "not a path under @OUT@"),
        ("f3 fit --out @OUT@/fits/../f3", "not a path under @OUT@"),
        ("f3 fit --out @OUT@/fits/f1", "not two products"),
        ("f3 fit --out @OUT@/fits/f1/again", "not two products"),
        ("f3 fit --out @OUT@/fits", "not two products"),
        ("a3 answer --fits @OUT@/fits/f9 --out @OUT@/answers/a3.csv", "no earlier stage makes"),
        (
            "a3 answer --fits @OUT@/fits/f1/checkpoint --out @OUT@/answers/a3.csv",
            "no earlier stage",
        ),
        ("a3 answer --fits x@OUT@/fits/f1 --out @OUT@/answers/a3.csv", "no earlier stage makes"),
        ("f3 fit --hourly x@IN@/h --out @OUT@/fits/f3", "not a path under @IN@"),
        ("f3 fit --hourly=@IN@/h --out @OUT@/fits/f3", "not a path under @IN@"),
        ("f3 fit --hourly @IN@ --out @OUT@/fits/f3", "not a path under @IN@"),
        ("f3 fit --hourly @IN@/ --out @OUT@/fits/f3", "not a path under @IN@"),
        ("f3 fit --hourly @IN@//h --out @OUT@/fits/f3", "not a path under @IN@"),
        ("f3 fit --hourly @IN@/./h --out @OUT@/fits/f3", "not a path under @IN@"),
        ("f3 fit --hourly @IN@/h/../../x --out @OUT@/fits/f3", "not a path under @IN@"),
        ("f3 fit --hourly @IN@/h@IN@/g --out @OUT@/fits/f3", "not a path under @IN@"),
    ],
)
def test_a_piece_whose_product_or_needs_cannot_be_told_is_refused(line: str, said: str) -> None:
    with pytest.raises(SystemExit, match=said):
        pieces_of(line, pieces_of(FITS))


def laid(root: Path, files: dict[str, str]) -> Path:
    """Inputs as a run lays them: each file at its path under ``root``."""
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text)
    return root


def test_a_piece_is_known_by_the_bytes_of_the_inputs_it_names_wherever_they_lie(
    tmp_path: Path,
) -> None:
    files = {"h/x.csv": "h", "h/deep/y.csv": "y", "g/x.csv": "g"}

    def known(name: str, **changed: str | None) -> dict[str, str]:
        given = {k: v for k, v in {**files, **changed}.items() if v is not None}
        pieces = pieces_of(FITS_APART, inputs=laid(tmp_path / name, given))
        return {p.label: p.command for p in pieces}

    here = known("here")
    # Not where the inputs lie, nor what else lies beside them.
    assert known("elsewhere/deeper") == here
    assert known("beside", **{"cells/c.csv": "opened", "h2/x.csv": "h"}) == here
    # What lies under a path a piece names, by name and bytes: that piece alone is another.
    for name, changed in (
        ("byte", {"h/deep/y.csv": "Y"}),
        ("more", {"h/z.csv": "z"}),
        ("renamed", {"h/x.csv": None, "h/x2.csv": "h"}),
        ("gone", {"h/x.csv": None, "h/deep/y.csv": None}),
    ):
        other = known(name, **changed)
        assert (other["f1"] != here["f1"], other["f2"]) == (True, here["f2"]), name

    # A file it names, by its bytes; and a file is not a directory, even an empty one of each.
    def file_named(name: str, files: dict[str, str]) -> str:
        line = "f1 fit --cells @IN@/c.csv --out @OUT@/f"
        return pieces_of(line, inputs=laid(tmp_path / name, files))[0].reads

    assert file_named("c1", {"c.csv": "c"}) != file_named("c2", {"c.csv": "C"})
    assert file_named("c3", {"c.csv": "c", "d.csv": "d"}) == file_named("c4", {"c.csv": "c"})
    (tmp_path / "empty-directory/c.csv").mkdir(parents=True)
    assert file_named("empty-file", {"c.csv": ""}) != file_named("empty-directory", {})
    # A piece that names no input, and any piece read with no inputs laid, reads nothing.
    fits = pieces_of(FITS_APART, inputs=tmp_path / "here")
    assert pieces_of(ANSWERS, fits, inputs=tmp_path / "here")[0].reads == ""
    assert {p.reads for p in pieces_of(FITS_APART)} == {""}


def test_a_piece_cannot_need_a_piece_of_its_own_stage() -> None:
    together = FITS + "f3 fit --from @OUT@/fits/f1 --out @OUT@/fits/f3\n"

    with pytest.raises(SystemExit, match="no earlier stage makes"):
        pieces_of(together)


def test_an_answer_stands_only_as_planned_and_on_the_products_it_was_made_from() -> None:
    fits = pieces_of(FITS)
    pieces = {p.label: p for p in (*fits, *pieces_of(ANSWERS, fits))}

    def of(label: str, reference: str, **made_from: str) -> Published:
        return Published(reference=reference, command=pieces[label].command, made_from=made_from)

    held = {
        "f1": of("f1", "one"),
        "f2": of("f2", "two"),
        "a1": of("a1", "a", f1="one", f2="two"),
        "a2": of("a2", "b", f2="an earlier two"),
    }

    assert current(pieces, held) == {"f1", "f2", "a1"}
    # Without one of the fits published, neither answer made from it stands.
    assert current(pieces, {k: v for k, v in held.items() if k != "f2"}) == {"f1"}
    # A record of an answer that names no product it was made from proves nothing.
    assert "a1" not in current(pieces, {**held, "a1": of("a1", "a")})
    # Nor does a product made by another command under the same label, or what was made from it.
    other = Published(reference="one", command="another command", made_from={})
    assert current(pieces, {**held, "f1": other}) == {"f2"}
    # A piece is what it runs and what it reads: the same line over other inputs is another.
    assert current({**pieces, "f1": replace(pieces["f1"], reads="other inputs")}, held) == {"f2"}
    assert pieces_of(FITS)[0].command == pieces["f1"].command


def test_a_product_is_its_pieces_last_unless_the_piece_was_started_again_or_withdrawn(
    bench: Bench,
) -> None:
    ledger = bench.ledger()
    ledger.record("f1", "published", reference="one", command="c", made_from={})
    ledger.record("f2", "published", reference="two", command="c", made_from={})
    ledger.record("f2", "published", reference="two again", command="c", made_from={})
    assert {k: v.reference for k, v in published(ledger.events()).items()} == {
        "f1": "one",
        "f2": "two again",
    }

    # A process that started again is writing over the product: the earlier one is not it.
    ledger.record("f1", "started")
    ledger.record("f1", "ended", status=3, seconds=1)
    ledger.record("f2", "withdrawn", why="the store no longer holds it")

    assert published(ledger.events()) == {}
    # Read again from the disk, the ledger says the same.
    assert published(bench.ledger().events()) == {}


def test_a_ledgers_last_line_cut_short_is_no_line_and_any_other_is_no_ledger(
    bench: Bench,
) -> None:
    ledger = bench.ledger()
    ledger.record("f1", "started")
    ledger.record("f1", "ended", status=0, seconds=1)
    path = bench.work / "ledger.jsonl"
    whole = path.read_text()
    path.write_text(whole + '{"label": "f1", "event": "publ')

    again = bench.ledger()
    assert [e["event"] for e in again.events()] == ["started", "ended"]
    # What is added next is a line of its own, not the end of the one cut short.
    again.record("f1", "published", reference="one", command="c", made_from={})
    assert path.read_text().count("\n") == 3
    assert [e["event"] for e in bench.ledger().events()] == ["started", "ended", "published"]

    path.write_text('{"label": "f1", "eve\n' + whole)
    with pytest.raises(SystemExit, match="is no ledger: line 1"):
        bench.ledger()


def test_a_disk_that_refuses_a_line_is_asked_again_and_then_the_error_is_raised(
    bench: Bench, monkeypatch: pytest.MonkeyPatch
) -> None:
    ledger = Ledger(bench.work / "ledger.jsonl", lambda: bench.clock, attempts=3, pause=0)
    opened = Path.open
    refusals = [OSError("the drive is away"), OSError("the drive is away")]

    def refusing(self: Path, *args: Any, **kwargs: Any) -> Any:  # Any: Path.open's own signature
        if self.name.startswith("ledger.jsonl") and refusals:
            if self.name == "ledger.jsonl":
                # As a write cut off leaves it: part of a line, then the error.
                with opened(self, "a") as ledger:
                    ledger.write('{"label": "f1", "ev')
            raise refusals.pop()
        return opened(self, *args, **kwargs)

    bench.work.mkdir(exist_ok=True)
    monkeypatch.setattr(Path, "open", refusing)
    ledger.record("f1", "started")
    assert [e["event"] for e in ledger.events()] == ["started"]
    # The file was written whole again: the part of a line the refusals left is not in it.
    assert [e["event"] for e in bench.ledger().events()] == ["started"]
    assert (bench.work / "ledger.jsonl").read_text().count("\n") == 1

    refusals.extend(OSError("gone") for _ in range(3))
    with pytest.raises(OSError, match="gone"):
        ledger.record("f1", "ended", status=0, seconds=1)
    # A line the disk never took is not one the ledger says it has.
    assert [e["event"] for e in ledger.events()] == ["started"]


def test_every_piece_runs_once_and_only_its_archive_in_the_store_counts(
    bench: Bench, capsys: pytest.CaptureFixture[str]
) -> None:
    assert bench.ran() == ["a1", "a2", "f1", "f2"]

    run = bench.run()
    assert run.left() == []
    assert (bench.root / "one/out/answers/a1.csv").read_text() == (
        "f1 generation 1; f2 generation 1"
    )
    # An archive holds the product under its own path, without the full weights.
    assert bench.store.files(bench.reference("f1"), bench.root / "look") == [
        "fits/f1/checkpoint/adapter_model.safetensors",
        "fits/f1/fit.json",
    ]
    assert bench.store.files(bench.reference("a2"), bench.root / "look2") == ["answers/a2.csv"]
    # The work directory holds the record, never a product.
    kept = sorted(p.name for p in bench.work.rglob("*") if p.is_file())
    labels = ("a1", "a2", "f1", "f2")
    assert kept == sorted(
        ["ledger.jsonl", "progress.txt", *(f"{x}.{end}" for x in labels for end in ("log", "out"))]
    )
    assert (bench.work / "progress.txt").read_text().splitlines()[0] == (
        "4 of 4 pieces published, 0 running"
    )
    # What happened is said as it happens, for a machine whose work directory dies with it.
    said = capsys.readouterr().out
    assert "[f1] exit 0 in 0 s" in said
    assert f"[f1] published {bench.reference('f1')}" in said
    # The ledger says of each product which piece it is and what it was made from.
    held = published(bench.ledger().events())
    assert held["a1"].made_from == {"f1": held["f1"].reference, "f2": held["f2"].reference}
    assert (held["f1"].made_from, held["f1"].command) == ({}, bench.stages[0][0].command)
    # Run again, nothing is.
    assert bench.ran() == []


def test_the_ledger_is_kept_in_the_store_each_time_a_piece_is_published(
    bench: Bench, capsys: pytest.CaptureFixture[str]
) -> None:
    bench.ran(FAILING="a1")

    kept = [line for line in capsys.readouterr().out.splitlines() if "the ledger so far" in line]
    assert len(kept) == 3
    # The last of them is the ledger as it stood when the last piece was published.
    last = kept[-1].removeprefix("the ledger so far: ")
    assert bench.store.files(last, bench.root / "kept") == ["ledger.jsonl"]
    lines = (bench.root / "kept/ledger.jsonl").read_text().splitlines()
    assert json.loads(lines[-1])["event"] == "published"


def test_a_process_sees_its_card_and_none_of_the_stores_settings(
    bench: Bench, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("EMBLEMA_ARTIFACT_STORE__SECRET_KEY", "a secret")
    monkeypatch.setenv("EMBLEMA_WORKER__DEVICE", "cuda")

    bench.run(cards=2)()

    seen = [call["seen"] for call in bench.called()]
    assert all("EMBLEMA_ARTIFACT_STORE__SECRET_KEY" not in s for s in seen)
    assert all(s["EMBLEMA_WORKER__DEVICE"] == "cuda" for s in seen)
    assert {s["CUDA_VISIBLE_DEVICES"] for s in seen} == {"0", "1"}
    assert all(call["arguments"][-2:] == ["--device", "cpu"] for call in bench.called())


def test_a_failed_fit_holds_its_answers_and_a_run_again_redoes_only_what_is_left(
    bench: Bench,
) -> None:
    assert bench.ran(FAILING="f1") == ["a2", "f1", "f2"]
    assert bench.run().left() == ["f1", "a1"]
    assert bench.stands() == {
        "f1": "failed with 3",
        "f2": "published",
        "a1": "waiting on f1",
        "a2": "published",
    }

    assert bench.ran() == ["a1", "f1"]
    assert bench.run().left() == []


def test_a_process_that_failed_publishes_nothing_whatever_it_left_on_the_disk(
    bench: Bench,
) -> None:
    bench.ran(FAILING_LATE="f1")

    assert (bench.root / "one/out/fits/f1/fit.json").exists()
    assert bench.stands()["f1"] == "failed with 4"
    assert "fits/f1" not in bench.store.put_paths


def test_a_piece_whose_arguments_changed_under_its_name_is_made_again(bench: Bench) -> None:
    bench.ran()
    fits = pieces_of(FITS.replace("--seed 2", "--seed 3"))
    bench.stages = (fits, pieces_of(ANSWERS, fits))

    # f2 is another fit now: it and the answers made from the f2 that was are not current.
    assert bench.run().left() == ["f2", "a1", "a2"]
    assert bench.stands()["f2"] == "published, but not as the plan and the products now are"
    # The fit as now planned comes out otherwise: the directory of the one that was, which the
    # fit would refuse to write over, is cleared, and what was made from the earlier one follows.
    assert bench.ran(GENERATION="2") == ["a1", "a2", "f2"]
    assert bench.run().left() == []
    assert (bench.root / "one/out/fits/f2/fit.json").read_text() == "f2 generation 2"


def test_an_answer_stands_when_its_fit_made_again_comes_out_the_same(bench: Bench) -> None:
    bench.ran()
    fits = pieces_of(FITS.replace("--seed 2", "--seed 3"))
    bench.stages = (fits, pieces_of(ANSWERS, fits))

    # The stand-in writes what it wrote before: the same archive, so the answers read no other.
    assert bench.ran() == ["f2"]
    assert bench.run().left() == []


def test_on_a_new_machine_no_fit_is_redone_and_an_answer_reads_the_fetched_products(
    bench: Bench,
) -> None:
    assert bench.ran(FAILING="a1") == ["a1", "a2", "f1", "f2"]

    # The first machine is gone; the ledger in the work directory is all that is left of it.
    assert bench.ran_on("two") == ["a1"]

    assert (bench.root / "two/out/answers/a1.csv").read_text() == (
        "f1 generation 1; f2 generation 1"
    )
    assert sorted(bench.store.fetched) == sorted([bench.reference("f1"), bench.reference("f2")])
    assert bench.run("two").left() == []
    # What no piece left to run needs is not fetched: a2's product stays in the store alone.
    assert not (bench.root / "two/out/answers/a2.csv").exists()


def test_inputs_laid_beside_leave_every_fit_standing_and_its_answers_read_them(
    bench: Bench,
) -> None:
    bench.inputs = laid(
        bench.root / "first", {"h/x.csv": "h", "g/x.csv": "g", "cells/c.csv": "old"}
    )
    bench.stages = (pieces_of(FITS_APART, inputs=bench.inputs), ())
    assert bench.ran() == ["f1", "f2"]

    # Another machine, the same inputs laid elsewhere and the answers' cells laid over them.
    bench.inputs = laid(
        bench.root / "second", {"h/x.csv": "h", "g/x.csv": "g", "cells/c.csv": "opened"}
    )
    fits = pieces_of(FITS_APART, inputs=bench.inputs)
    bench.stages = (fits, pieces_of(ANSWERS_LATER, fits, inputs=bench.inputs))

    assert bench.ran_on("two") == ["a1"]
    assert (bench.root / "two/out/answers/a1.csv").read_text() == (
        "f1 generation 1; f2 generation 1; opened"
    )
    assert [len(bench.events(fit, "started")) for fit in ("f1", "f2")] == [1, 1]
    assert bench.run("two").left() == []


def test_inputs_laid_over_a_file_a_fit_reads_make_that_fit_again_and_no_other(
    bench: Bench,
) -> None:
    bench.inputs = laid(bench.root / "first", {"h/x.csv": "h", "g/x.csv": "g"})
    bench.stages = (pieces_of(FITS_APART, inputs=bench.inputs), ())
    bench.ran()

    bench.inputs = laid(
        bench.root / "second", {"h/x.csv": "h, laid over", "g/x.csv": "g", "cells/c.csv": "c"}
    )
    fits = pieces_of(FITS_APART, inputs=bench.inputs)
    bench.stages = (fits, pieces_of(ANSWERS_LATER, fits, inputs=bench.inputs))

    assert bench.ran_on("two") == ["a1", "f1"]
    assert bench.run("two").left() == []


def test_only_what_a_piece_still_to_run_needs_is_fetched(bench: Bench) -> None:
    bench.ran(FAILING="a2")

    assert bench.ran_on("two") == ["a2"]

    # a2 reads f2 alone: f1, which only the answer already published read, stays where it is.
    assert bench.store.fetched == [bench.reference("f2")]
    assert not (bench.root / "two/out/fits/f1").exists()


def test_a_product_that_did_not_reach_the_store_is_offered_again_and_then_not_done(
    bench: Bench,
) -> None:
    bench.store.refused = {"fits/f1"}

    assert bench.ran() == ["a2", "f1", "f2"]
    # Once as the fit ended, and once more at the end of each stage.
    assert bench.store.put_paths.count("fits/f1") == 3
    assert bench.stands()["f1"] == "not published"
    assert bench.stands()["a1"] == "waiting on f1"

    bench.store.refused = set()
    assert bench.ran() == ["a1", "f1"]
    assert bench.run().left() == []


def test_a_product_the_store_takes_at_the_second_offer_is_done(bench: Bench) -> None:
    bench.store.refused_once = {"fits/f1"}

    assert bench.ran() == ["a1", "a2", "f1", "f2"]

    assert bench.store.put_paths.count("fits/f1") == 2
    assert bench.run().left() == []


def test_a_product_the_store_no_longer_holds_is_made_again(bench: Bench) -> None:
    bench.ran(FAILING="a1")
    bench.store.forget(bench.reference("f1"))

    # On a new machine a1 needs f1, which is nowhere: f1 is fitted again, f2 only fetched.
    assert bench.ran_on("two") == ["a1", "f1"]

    events = [(e["label"], e["event"]) for e in bench.ledger().events()]
    assert ("f1", "withdrawn") in events
    assert bench.run("two").left() == []


def test_a_withdrawn_piece_has_what_it_needs_laid_for_it_in_turn(bench: Bench) -> None:
    first = pieces_of("a fit --out @OUT@/a")
    second = pieces_of("b fit --from @OUT@/a --out @OUT@/b", first)
    third = pieces_of("c answer --fits @OUT@/b --out @OUT@/c.csv", (*first, *second))
    bench.stages = (first, second, third)
    bench.ran(FAILING="c")
    bench.store.forget(bench.reference("b"))

    # c needs b, which is gone: b is to run again, and for that a is fetched.
    assert bench.ran_on("two") == ["b", "c"]

    assert bench.store.fetched == [bench.reference("a")]
    assert bench.run("two").left() == []


def test_an_answer_of_a_fit_made_again_otherwise_is_made_again_too(bench: Bench) -> None:
    bench.ran(FAILING="a1")
    was = bench.reference("a2")
    bench.store.forget(bench.reference("f2"))

    # f2 comes out otherwise this time, so a2, made from the f2 that was, no longer stands.
    assert bench.ran_on("two", GENERATION="2") == ["a1", "a2", "f2"]

    assert (bench.root / "two/out/answers/a2.csv").read_text() == "f2 generation 2"
    assert bench.reference("a2") != was
    assert bench.run("two").left() == []


def test_a_store_that_does_not_answer_withdraws_nothing(bench: Bench) -> None:
    bench.ran(FAILING="a1")
    bench.store.down = True

    assert bench.ran_on("two") == []

    events = [(e["label"], e["event"]) for e in bench.ledger().events()]
    assert ("f1", "withdrawn") not in events
    assert ("f1", "unfetched") in events
    assert bench.stands("two")["a1"] == "waiting on f1, f2"
    assert bench.stands("two")["f1"] == "published"


def test_a_fetch_cut_short_leaves_no_product_to_be_read(bench: Bench) -> None:
    bench.ran(FAILING="a1")
    bench.store.cut_short = True

    assert bench.ran_on("two") == []

    assert not (bench.root / "two/out/fits").exists()
    assert list((bench.root / "two/out/.fetching").iterdir()) == []
    bench.store.cut_short = False
    assert bench.ran_on("two") == ["a1"]


def test_a_product_on_the_disk_that_is_not_the_stores_is_replaced(bench: Bench) -> None:
    bench.ran(FAILING="a1")
    # Another run's fit under the same path, with a file this run's fit does not have.
    foreign = bench.root / "two/out/fits/f1"
    foreign.mkdir(parents=True)
    (foreign / "fit.json").write_text("another run's")
    (foreign / "extra.bin").write_text("left behind")

    assert bench.ran_on("two") == ["a1"]

    assert (bench.root / "two/out/answers/a1.csv").read_text() == (
        "f1 generation 1; f2 generation 1"
    )
    assert not (foreign / "extra.bin").exists()


def test_a_product_gone_from_the_disk_is_fetched_whatever_its_mark_says(bench: Bench) -> None:
    bench.ran(FAILING="a1")
    shutil.rmtree(bench.root / "one/out/fits/f1")

    assert bench.ran() == ["a1"]

    assert bench.store.fetched == [bench.reference("f1")]


def test_several_pieces_at_once_each_leave_whole_lines_in_the_ledger(
    bench: Bench, monkeypatch: pytest.MonkeyPatch
) -> None:
    many = "\n".join(f"f{n} fit --out @OUT@/fits/f{n}" for n in range(8))
    bench.stages = (pieces_of(many),)
    monkeypatch.setenv("SLOW", "0.05")

    bench.run(workers=4)()

    events = bench.ledger().events()
    assert sorted(str(e["label"]) for e in events if e["event"] == "published") == sorted(
        f"f{n}" for n in range(8)
    )
    assert len(events) == 3 * 8
    assert events == [json.loads(x) for x in (bench.work / "ledger.jsonl").read_text().splitlines()]


def test_no_piece_is_started_past_the_cutoff_and_a_running_one_is_stopped(
    bench: Bench, monkeypatch: pytest.MonkeyPatch
) -> None:
    bench.run(claim_until=time.time() - 1)()
    assert bench.called() == []
    assert bench.stands()["f1"] == "not started: past the cutoff"

    monkeypatch.setenv("SLOW", "60")
    began = time.monotonic()
    bench.run(stop_at=time.time() + 1)()

    assert time.monotonic() - began < 30
    took = {str(e["label"]): e for e in bench.ledger().events() if e["event"] == "ended"}
    assert {took[label]["status"] for label in ("f1", "f2")} == {STOPPED}
    assert published(bench.ledger().events()) == {}


def alive(pid: int) -> bool:
    """Whether the process still runs; one that ended but is not yet reaped (a zombie) does not.

    Where no init reaps orphans, as in a container whose first process is pytest, an ended
    process keeps its entry, and signalling it alone would read it as alive.
    """
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    state = subprocess.run(
        ["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True, check=False
    ).stdout.strip()
    return bool(state) and not state.startswith("Z")


def test_a_stop_ends_the_pieces_running_with_all_they_started_and_starts_no_other(
    bench: Bench, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SLOW", "60")
    monkeypatch.setenv("WITH_A_CHILD", "1")
    run = bench.run(workers=1)
    child = Path(str(bench.calls) + ".child")

    def interrupt() -> None:
        wait_for(child)
        time.sleep(0.2)
        run.stop()

    threading.Thread(target=interrupt).start()
    began = time.monotonic()

    whole = run()

    assert whole is False
    assert time.monotonic() - began < 30
    # One piece had started; the worker took no other, and what the piece started is gone too.
    assert [call["label"] for call in bench.called()] == ["f1"]
    events = bench.ledger().events()
    assert [e["label"] for e in events if e["event"] == "started"] == ["f1"]
    wait_for_death = time.monotonic() + 10
    while alive(int(child.read_text())) and time.monotonic() < wait_for_death:
        time.sleep(0.1)
    assert not alive(int(child.read_text()))
    assert bench.stands()["f1"] == f"failed with {STOPPED}"


def wait_for(path: Path) -> None:
    until = time.monotonic() + 20
    while not (path.exists() and path.read_text()) and time.monotonic() < until:
        time.sleep(0.05)


def test_one_run_at_a_time_works_in_a_products_directory(bench: Bench) -> None:
    out = bench.root / "one/out"
    out.mkdir(parents=True)
    with (out / ".running").open("w") as held:
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)

        with pytest.raises(SystemExit, match="another run is at work"):
            bench.run()()

    # Once the first has let go, the directory is free again.
    assert bench.run()() is True


def test_a_process_left_behind_holds_what_it_was_given_to_keep(tmp_path: Path) -> None:
    def locked() -> bool:
        with (tmp_path / "lock").open("w") as again:
            try:
                fcntl.flock(again, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                return True
        return False

    sleeping = [sys.executable, "-c", "import time; time.sleep(60)"]
    with (tmp_path / "lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        kept = started(
            sleeping, out=subprocess.DEVNULL, log=subprocess.DEVNULL, keeping=[lock.fileno()]
        )
        other = started(sleeping, out=subprocess.DEVNULL, log=subprocess.DEVNULL)

    # The one that opened the lock has let go; the process given it still holds it.
    assert locked()
    ended(other)
    assert locked()
    ended(kept)
    assert not locked()


def test_a_piece_that_ended_well_leaves_nothing_it_started_running(
    bench: Bench, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("WITH_A_CHILD", "1")
    bench.stages = (pieces_of("f1 fit --out @OUT@/fits/f1"),)

    assert bench.run()() is True

    assert not alive(int(Path(str(bench.calls) + ".child").read_text()))


def test_a_line_the_disk_refused_after_the_product_was_stored_is_made_good_at_the_stages_end(
    bench: Bench, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    record = Ledger.record
    refused: list[str] = []

    def refusing(self: Ledger, label: str, event: str, **fields: object) -> None:
        if (label, event) == ("f1", "ended") and not refused:
            refused.append(label)
            raise OSError("the drive is away")
        record(self, label, event, **fields)

    monkeypatch.setattr(Ledger, "record", refusing)

    assert bench.ran() == ["a1", "a2", "f1", "f2"]

    # The worker went on, the product was not lost, and the answers found it published.
    assert bench.run().left() == []
    assert "[f1] not recorded" in capsys.readouterr().out


def test_with_no_one_left_to_read_it_a_line_is_dropped_and_the_run_goes_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gone = (tmp_path / "gone").open("w")
    gone.close()
    monkeypatch.setattr(sys, "stdout", gone)

    say("a line")


def test_a_run_continues_from_another_runs_ledger_and_refuses_a_third(bench: Bench) -> None:
    bench.ran(FAILING="a1")
    earlier = bench.work / "ledger.jsonl"
    bench.work = bench.root / "elsewhere"

    bench.ledger().continue_from(earlier, "m" * 64)
    bench.ledger().continue_from(earlier, "m" * 64)

    events = bench.ledger().events()
    assert len(events) == len(earlier.read_text().splitlines())
    assert {e["continues"] for e in events} == {"m" * 64}
    assert bench.ran_on("two") == ["a1"]
    with pytest.raises(SystemExit, match="holds another run"):
        bench.ledger().continue_from(earlier, "n" * 64)
    bench.work = bench.root / "a third place"
    with pytest.raises(SystemExit, match="holds no ledger"):
        bench.ledger().continue_from(bench.root / "nowhere/ledger.jsonl", "m" * 64)


def test_the_store_keeps_the_products_a_number_of_days_from_the_oldest(bench: Bench) -> None:
    assert bench.run().record(kept_days=7)["products_kept_until"] is None
    bench.ran(FAILING="a1 f2")
    bench.clock += timedelta(days=2)
    bench.ran(FAILING="a1")

    record = bench.run().record(kept_days=7, name="n", commit="c")

    assert record["products_kept_until"] == "2026-01-08"
    assert (record["name"], record["commit"], record["left"]) == ("n", "c", ["a1"])
    assert record["pieces"] == bench.run().standing()


SCRIPTS = {
    "put_archive.py": """
import os, sys, time
said = open("say.txt").read()
open("asked.txt", "a").write("put\\n")
if said == "hang":
    import subprocess
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    open("child.txt", "w").write(str(child.pid))
    time.sleep(60)
if said == "fail":
    sys.exit(1)
print("3 files, 0.1 MB", file=sys.stderr)
print(said)
""",
    "fetch_published.py": """
import sys
said = open("say.txt").read()
if said == "fail":
    sys.exit("a traceback\\nthe server said no")
open("asked.txt", "w").write(" ".join(sys.argv[1:]))
print(said)
""",
}
REFERENCE = f"transient/sha256/{'c' * 64} sha256:{'c' * 64}"


@pytest.fixture
def scripts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    (tmp_path / "scripts").mkdir()
    for name, text in SCRIPTS.items():
        (tmp_path / "scripts" / name).write_text(text)
    monkeypatch.chdir(tmp_path)
    return tmp_path / "say.txt"


def test_the_stores_scripts_are_believed_only_when_they_end_well_and_say_a_reference(
    scripts: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    store = ScriptStore([sys.executable], limit=20, attempts=2, pause=0)

    scripts.write_text(REFERENCE)
    assert store.put(Path("out"), ["fits/f1"], ["*.bin"]) == REFERENCE
    assert store.fetch(REFERENCE, Path("out")) is True
    assert Path("asked.txt").read_text() == f"archive {'c' * 64} out"
    for said in ("fail", "a line that is no reference", f"{REFERENCE} and more", ""):
        scripts.write_text(said)
        assert store.put(Path("out"), ["fits/f1"], []) is None
    scripts.write_text("fail")
    assert store.fetch(REFERENCE, Path("out")) is False
    assert "scripts/fetch_published.py failed: the server said no" in capsys.readouterr().out
    # A reference the ledger got wrong is asked of no script.
    scripts.write_text("yes")
    assert store.fetch("no reference", Path("out")) is False
    assert store.holds("no reference") is None


def test_asking_the_store_tells_no_from_no_answer(scripts: Path) -> None:
    store = ScriptStore([sys.executable], limit=20, pause=0)

    scripts.write_text("yes")
    assert store.holds(REFERENCE) is True
    assert Path("asked.txt").read_text() == f"holds {'c' * 64}"
    scripts.write_text("no")
    assert store.holds(REFERENCE) is False
    for said in ("fail", "perhaps"):
        scripts.write_text(said)
        assert store.holds(REFERENCE) is None


def test_a_transfer_that_stalls_is_ended_at_the_limit_with_all_it_started(scripts: Path) -> None:
    scripts.write_text("hang")
    began = time.monotonic()

    store = ScriptStore([sys.executable], limit=1, attempts=2, pause=0)
    assert store.put(Path("out"), ["x"], []) is None

    assert time.monotonic() - began < 20
    assert Path("asked.txt").read_text() == "put\nput\n"
    assert not alive(int(Path("child.txt").read_text()))
    assert ScriptStore(["no-such-interpreter"], limit=5, pause=0).holds(REFERENCE) is None


def test_a_refused_transfer_is_tried_again_after_a_pause_and_none_starts_past_the_end(
    scripts: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scripts.write_text("fail")
    began = time.monotonic()

    assert (
        ScriptStore([sys.executable], limit=20, attempts=3, pause=0.3).put(Path("o"), ["x"], [])
        is None
    )

    assert time.monotonic() - began >= 0.6
    assert Path("asked.txt").read_text() == "put\nput\nput\n"
    # Past the time the session ends at, the store is not asked at all.
    Path("asked.txt").unlink()
    scripts.write_text(REFERENCE)
    # Nor is a pause waited out that would end past it.
    scripts.write_text("fail")
    began = time.monotonic()
    soon = ScriptStore([sys.executable], limit=20, attempts=3, pause=30, until=time.time() + 5)
    assert soon.put(Path("o"), ["x"], []) is None
    assert time.monotonic() - began < 5
    assert Path("asked.txt").read_text() == "put\n"
    Path("asked.txt").unlink()
    scripts.write_text(REFERENCE)
    late = ScriptStore([sys.executable], limit=20, pause=0, until=time.time() - 1)
    begun: list[object] = []
    monkeypatch.setattr(adaptation_run, "started", lambda *a, **k: begun.append(a))
    assert late.put(Path("o"), ["x"], []) is None
    assert begun == []


def test_a_reference_is_a_transient_archives_key_and_its_checksum() -> None:
    assert digest_of(REFERENCE) == "c" * 64
    for other in (f"durable/sha256/{'c' * 64} sha256:{'c' * 64}", f"transient/sha256/{'c' * 64}"):
        with pytest.raises(ValueError, match="no transient archive"):
            digest_of(other)
    with pytest.raises(ValueError, match="no transient archive"):
        digest_of(f"transient/sha256/{'c' * 64} sha256:{'d' * 64}")


def test_a_run_is_read_back_from_its_manifest_with_every_product_published(
    bench: Bench,
) -> None:
    bench.ran(FAILING="a1")
    record = bench.run().record(kept_days=7, name="n")
    (bench.work / "run.json").write_text(json.dumps(record))
    store = LocalDirectoryArtifactStore(bench.root / "store")
    kept = files_of(bench.work, ["run.json", "ledger.jsonl", "logs"])
    manifest = store.put(archived(bench.work, kept), Retention.TRANSIENT).checksum.digest

    said = fetch_run(store, manifest, bench.root / "back")

    back = bench.root / "back"
    assert sorted(str(p.relative_to(back)) for p in back.rglob("*") if p.is_file())[:4] == [
        "answers/a2.csv",
        "fits/f1/checkpoint/adapter_model.safetensors",
        "fits/f1/fit.json",
        "fits/f2/checkpoint/adapter_model.safetensors",
    ]
    assert (back / "ledger.jsonl").read_text() == (bench.work / "ledger.jsonl").read_text()
    assert (back / "logs/f1.log").exists()
    assert [line.split(":")[0] for line in said] == ["f1", "f2", "a1", "a2"]
    assert said[2] == "a1: failed with 3"
    # What the record says is left is not unpacked, whatever archive of it the store has.
    stale = {**record, "left": ["a1", "a2"]}
    (bench.work / "run.json").write_text(json.dumps(stale))
    kept = files_of(bench.work, ["run.json", "ledger.jsonl", "logs"])
    other = store.put(archived(bench.work, kept), Retention.TRANSIENT).checksum.digest
    assert fetch_run(store, other, bench.root / "partly")[3] == "a2: published"
    assert not (bench.root / "partly/answers").exists()
    # A product gone from the store since is named, after the others were unpacked.
    bench.store.forget(bench.reference("f2"))
    with pytest.raises(SystemExit, match="no longer holds f2"):
        fetch_run(store, manifest, bench.root / "again")
    assert (bench.root / "again/fits/f1/fit.json").exists()


def test_a_manifest_of_a_cell_that_ran_nothing_reads_back_as_its_log(bench: Bench) -> None:
    bench.work.mkdir()
    (bench.work / "cell.log").write_text("torch is not 2.14.1: nothing is fitted\n")
    store = LocalDirectoryArtifactStore(bench.root / "store")
    kept = archived(bench.work, files_of(bench.work, ["cell.log"]))
    manifest = store.put(kept, Retention.TRANSIENT).checksum.digest

    said = fetch_run(store, manifest, bench.root / "back")

    assert said == ["no run was recorded: cell.log says why"]
    assert (bench.root / "back/cell.log").exists()


def test_a_running_piece_keeps_each_point_it_marks_in_the_store_whole_as_it_runs(
    bench: Bench,
) -> None:
    bench.ran(POINTS="3", POINT_SLEEP="0.3")

    lines = [e for e in bench.ledger().events() if e["label"] == "f1"]
    kept = [e for e in lines if e["event"] == "kept"]
    ended = next(n for n, e in enumerate(lines) if e["event"] == "ended")
    # Looked for while the process ran: points kept before it ended, each once, by step.
    assert kept
    assert all(lines.index(e) < ended for e in kept)
    steps = [int(str(e["step"])) for e in kept]
    assert steps == sorted(set(steps))
    assert set(steps) <= {1, 2, 3}
    # A point's archive holds every file of it; the product's leaves out what the run excludes.
    assert bench.store.files(str(kept[0]["reference"]), bench.root / "point") == [
        "fits/f1/checkpoint-1/adapter_model.safetensors",
        "fits/f1/checkpoint-1/kept.json",
        "fits/f1/checkpoint-1/model.safetensors",
        "fits/f1/checkpoint-1/optimizer.pt",
        "fits/f1/fit.json",
    ]
    assert "fits/f1/checkpoint-1/model.safetensors" not in bench.store.files(
        bench.reference("f1"), bench.root / "product"
    )


def test_a_piece_that_died_goes_on_from_its_last_kept_point_on_another_machine(
    bench: Bench,
) -> None:
    bench.ran(POINTS="3", DIE_AFTER="f1:2")
    assert [e["step"] for e in bench.events("f1", "kept")] == [1, 2]
    assert bench.stands()["f1"] == "failed with 9"

    bench.ran_on("two", POINTS="3")

    assert bench.resumed("f1") == [0, 2]
    assert bench.events("f1", "started")[-1]["resumed_from"] == 2
    assert bench.run("two").left() == []
    product = bench.store.files(bench.reference("f1"), bench.root / "product")
    assert [p for p in product if p.endswith("adapter_model.safetensors")] == [
        "fits/f1/checkpoint-1/adapter_model.safetensors",
        "fits/f1/checkpoint-2/adapter_model.safetensors",
        "fits/f1/checkpoint-3/adapter_model.safetensors",
        "fits/f1/checkpoint/adapter_model.safetensors",
    ]


def test_on_its_own_machine_a_piece_goes_on_from_its_points_where_they_lie(bench: Bench) -> None:
    bench.ran(POINTS="3", DIE_AFTER="f1:2")
    kept = {str(e["reference"]) for e in bench.events("f1", "kept")}

    bench.ran(POINTS="3")

    assert bench.resumed("f1") == [0, 2]
    assert not kept & set(bench.store.fetched)


def test_a_point_the_store_no_longer_gives_starts_the_piece_afresh_and_says_why(
    bench: Bench,
) -> None:
    bench.ran(POINTS="2", DIE_AFTER="f1:2")
    bench.store.forget(str(bench.events("f1", "kept")[0]["reference"]))

    bench.ran_on("two", POINTS="2")

    assert bench.events("f1", "unlaid")[-1]["why"] == "the store gave no point 1"
    assert bench.events("f1", "started")[-1]["resumed_from"] is None
    assert bench.resumed("f1") == [0, 0]
    assert bench.run("two").left() == []


def test_a_line_short_of_what_its_last_point_needs_lays_nothing_and_says_why(
    bench: Bench,
) -> None:
    bench.ran(POINTS="3", DIE_AFTER="f1:2")
    ledger = bench.work / "ledger.jsonl"
    lines = ledger.read_text().splitlines(keepends=True)
    first = next(i for i, line in enumerate(lines) if json.loads(line).get("step") == 1)
    ledger.write_text("".join(lines[:first] + lines[first + 1 :]))

    bench.ran_on("two", POINTS="3")

    said = bench.events("f1", "unlaid")[-1]["why"]
    assert said == "the points laid do not hold all the last one needs"
    assert bench.resumed("f1") == [0, 0]


def test_points_kept_under_another_command_are_not_laid(bench: Bench) -> None:
    bench.ran(POINTS="2", DIE_AFTER="f1:2")
    fits = pieces_of(FITS.replace("--seed 1", "--seed 3"))
    bench.stages = (fits, pieces_of(ANSWERS, fits))

    bench.ran_on("two", POINTS="2")

    assert bench.events("f1", "started")[-1]["resumed_from"] is None
    assert bench.resumed("f1") == [0, 0]


def test_a_fresh_start_begins_a_line_whose_points_are_kept_and_laid_anew(bench: Bench) -> None:
    bench.ran(POINTS="3", DIE_AFTER="f1:2")
    first = {e["lineage"] for e in bench.events("f1", "kept")}
    # Laid back, but the process starts afresh (as a fit on another kind of machine would).
    bench.ran_on("two", POINTS="3", FRESH="1", DIE_AFTER="f1:1")
    second = [e for e in bench.events("f1", "kept") if e["lineage"] not in first]
    assert [e["step"] for e in second] == [1]

    bench.ran_on("three", POINTS="3")

    assert bench.events("f1", "started")[-1]["resumed_from"] == 1
    assert bench.resumed("f1") == [0, 0, 1]


def test_a_file_that_is_no_mark_is_said_and_the_points_are_kept_all_the_same(
    bench: Bench, capsys: pytest.CaptureFixture[str]
) -> None:
    bench.ran(POINTS="2", DIE_AFTER="f1:2", BROKEN_MARK="1")

    assert "[f1] fits/f1/checkpoint-0/kept.json is no mark" in capsys.readouterr().out
    assert [e["step"] for e in bench.events("f1", "kept")] == [1, 2]


def test_a_point_the_store_did_not_take_is_offered_again_at_the_stages_end(
    bench: Bench,
) -> None:
    # No look while the process runs: the look after it ends is refused, the stage's end is not.
    bench.poll = 60
    bench.store.refused_once.add("fits/f1/fit.json fits/f1/checkpoint-1")
    bench.ran(POINTS="2", DIE_AFTER="f1:2")

    assert [e["step"] for e in bench.events("f1", "kept")] == [1, 2]
    # A point kept after the process ended leaves the piece where its end put it.
    assert bench.stands()["f1"] == "failed with 9"


def test_the_store_keeps_the_points_a_piece_would_go_on_from_a_number_of_days(
    bench: Bench,
) -> None:
    assert bench.run().record(kept_days=7)["progress_kept_until"] is None
    bench.ran(POINTS="2", DIE_AFTER="f1:2")

    assert bench.run().record(kept_days=7)["progress_kept_until"] == "2026-01-08"


def test_points_of_a_piece_not_run_here_are_not_kept_under_its_new_command(bench: Bench) -> None:
    bench.ran(POINTS="2", DIE_AFTER="f1:2")
    fits = pieces_of(FITS.replace("--seed 1", "--seed 3"))
    bench.stages = (fits, pieces_of(ANSWERS, fits))

    bench.run(claim_until=time.time() - 1)()

    commands = {e["command"] for e in bench.events("f1", "kept")}
    assert bench.stages[0][0].command not in commands
    assert bench.events("f1", "unclaimed")


def test_a_ledger_the_disk_refuses_while_a_piece_runs_does_not_end_it(
    bench: Bench, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    real = Ledger.record
    refused: list[str] = []

    def record(self: Ledger, label: str, event: str, **fields: object) -> None:
        if event == "kept" and not refused:
            refused.append(label)
            raise OSError("the disk said no")
        real(self, label, event, **fields)

    monkeypatch.setattr(Ledger, "record", record)
    bench.ran(POINTS="3", POINT_SLEEP="0.2")

    assert refused
    assert "points not recorded, looked for again: the disk said no" in capsys.readouterr().out
    assert bench.run().left() == []


def test_a_piece_is_stopped_at_its_time_whatever_its_points_take_to_keep(
    bench: Bench, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("POINTS", "40")
    monkeypatch.setenv("POINT_SLEEP", "0.2")
    # Each point takes longer to keep than the fit takes to mark the next.
    bench.store.slow = 0.5
    stop = time.time() + 1.5
    bench.run(stop_at=stop)()

    out = bench.root / "one/out/fits/f1"
    bench.store.slow = 0.0
    made = [p.stat().st_mtime for p in out.glob("checkpoint-*")]
    assert made
    assert max(made) < stop + 1.0
    assert bench.events("f1", "ended")[-1]["status"] == STOPPED
