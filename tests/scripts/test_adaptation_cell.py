"""The forecaster's fine-tuning cell: its plan, its own rules, and the whole cell on stand-ins."""

import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from emblema.shared.adapters.storage.local_directory import LocalDirectoryArtifactStore
from emblema.shared.kernel.retention import Retention
from scripts.adaptation_cell import (
    TORCH_INDEX,
    WEIGHTS,
    cell_of,
    main,
    place_of,
    read_plan,
    wrapped,
)
from scripts.cell_parts import COLAB, KAGGLE, MAC, Platform, faults_of
from scripts.fetch_published import fetch_run
from scripts.forecaster_pins import FORECASTER, TORCH
from scripts.put_archive import archived, files_of

REPO = Path(__file__).resolve().parents[2]
COMMIT = "a" * 40
INPUTS = "b" * 64
FITS = (
    "f1 fit --hourly @IN@/h --glob * --seed 1 --out @OUT@/fits/f1 " + " ".join(["--x 1"] * 30),
    "f2 fit --hourly @IN@/h --seed 2 --out @OUT@/fits/f2",
)
ANSWERS = (
    "a1 answer --fits @OUT@/fits/f1 @OUT@/fits/f2 --out @OUT@/answers/a1.csv",
    "a2 answer --fits @OUT@/fits/f2 --out @OUT@/answers/a2.csv",
)


def plan_file(tmp_path: Path, **changed: object) -> Path:
    """A plan's files, the fits given as ``fits`` in place of the usual two."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    fits = changed.pop("fits", FITS)
    answers = changed.pop("answers", ANSWERS)
    assert isinstance(fits, tuple)
    assert isinstance(answers, tuple)
    (tmp_path / "fits.txt").write_text("# the fits\n" + "\n".join(fits) + "\n")
    (tmp_path / "answers.txt").write_text("".join(f"{answer}\n" for answer in answers))
    fields: dict[str, object] = {
        "name": "run",
        "commit": COMMIT,
        "inputs": INPUTS,
        "fits": "fits.txt",
        "answers": "answers.txt",
        **changed,
    }
    lines = [f"{key} = {json.dumps(value)}" for key, value in fields.items()]
    (tmp_path / "plan.toml").write_text("\n".join(lines) + "\n")
    return tmp_path / "plan.toml"


def test_the_plan_reads_its_pieces_and_what_each_makes_and_needs(tmp_path: Path) -> None:
    plan = read_plan(plan_file(tmp_path, per_card=3, continues="c" * 64, kept_days=5))

    assert (plan.name, plan.commit, plan.inputs) == ("run", COMMIT, (INPUTS,))
    assert (plan.per_card, plan.cards, plan.continues, plan.kept_days) == (3, 1, "c" * 64, 5)
    assert [(p.label, p.product, p.needs) for p in (*plan.fits, *plan.answers)] == [
        ("f1", "fits/f1", ()),
        ("f2", "fits/f2", ()),
        ("a1", "answers/a1.csv", ("f1", "f2")),
        ("a2", "answers/a2.csv", ("f2",)),
    ]
    assert read_plan(plan_file(tmp_path / "plain")).kept_days == 7
    several = read_plan(plan_file(tmp_path / "several", inputs=[INPUTS, "c" * 64]))
    assert several.inputs == (INPUTS, "c" * 64)


@pytest.mark.parametrize(
    ("changed", "said"),
    [
        ({"commit": "abc"}, "40 hex"),
        ({"inputs": "abc"}, "by its digest"),
        ({"inputs": []}, "by its digest"),
        ({"inputs": [INPUTS, "abc"]}, "by its digest"),
        ({"inputs": [INPUTS, INPUTS]}, "each archive once"),
        ({"inputs": [1]}, "by a list of digests"),
        ({"inputs": [["x"]]}, "by a list of digests"),
        ({"inputs": 5}, "by a list of digests"),
        ({"continues": "abc"}, "by its digest"),
        ({"name": "a run"}, "no plain directory name"),
        ({"per_card": 0}, "at least"),
        ({"cards": 0}, "at least"),
        ({"kept_days": 0}, "at least"),
        ({"fits": ()}, "fits nothing"),
        ({"fits": ("f1 fit --out @W@/fits/f1",)}, "products go under @OUT@"),
        ({"fits": ("f1 fit --out @OUT@/fits/f1", "a1 fit --out @OUT@/fits/x")}, "named once"),
        ({"fits": ("f1 fit --mode full --out @OUT@/fits/f1",)}, "tune every weight"),
        ({"fits": ("f1 series --out @OUT@/fits/f1",)}, "neither of"),
        ({"card_names": ["NVIDIA A100; rm -rf /"]}, "a card is named by"),
    ],
)
def test_a_malformed_plan_or_piece_is_refused(
    tmp_path: Path, changed: dict[str, object], said: str
) -> None:
    fits = changed.get("fits", FITS)
    path = plan_file(tmp_path, **changed)
    if fits != FITS and "named once" not in said:
        # The answers read fits these plans do not make: the fits are refused first.
        (tmp_path / "answers.txt").write_text("")

    with pytest.raises(SystemExit, match=said):
        read_plan(path)


@pytest.mark.parametrize("platform", [COLAB, KAGGLE, MAC], ids=lambda p: p.name)
def test_a_cell_keeps_its_rules_on_every_platform(tmp_path: Path, platform: Platform) -> None:
    plan = read_plan(plan_file(tmp_path))

    cell = cell_of(plan, platform)

    assert faults_of(cell) == []
    assert cell.startswith("#!/bin/bash" if platform.hosted else "%%bash")
    assert all(pin in cell for pin in FORECASTER)
    assert f"--device {platform.device}" in cell
    assert all(f"'{glob}'" in cell for glob in WEIGHTS)
    # Every piece is in the cell as the plan wrote it, over lines a notebook shows whole.
    for piece in (*FITS, *ANSWERS):
        assert "\n".join(wrapped(piece)) in cell
    assert "main < /dev/null 2>&1 | tee -a $W/cell.log" in cell
    assert cell.rstrip().endswith("exit 0")


def test_each_platform_runs_the_pieces_its_own_way(tmp_path: Path) -> None:
    shared = cell_of(read_plan(plan_file(tmp_path / "a", per_card=3)), COLAB)
    assert "--workers 3 --cards 0" in shared
    assert "nvidia-cuda-mps-control -d" in shared
    assert f'!= "{TORCH}")' in shared
    assert "nothing is fitted" in shared
    assert "--out $ROOT/out/run" in shared

    dealt = cell_of(read_plan(plan_file(tmp_path / "b", cards=2)), KAGGLE)
    assert "--workers 2 --cards 2" in dealt
    assert "nvidia-cuda-mps-control -d" not in dealt
    assert "CUTOFF=$(( START + ${SESSION_SECONDS:-37800} ))" in dealt
    assert "W=${CELL_WORK:-/kaggle/working}/run" in dealt
    assert f"INDEX={TORCH_INDEX['kaggle']}" in dealt

    hosted = cell_of(read_plan(plan_file(tmp_path / "c")), MAC)
    assert "--workers 1 --cards 0" in hosted
    assert f"--with torch=={TORCH}" in hosted
    assert "uv run --isolated --no-project" in hosted
    assert "pip install" not in hosted
    # Nothing is laid in the tree but under the run's own directory.
    assert "--out $W/out/run" in hosted
    assert "I=$W/inputs/" in hosted

    continued = cell_of(read_plan(plan_file(tmp_path / "d", continues="c" * 64)), COLAB)
    assert f"CONTINUES={'c' * 64}" in continued
    assert "--continues $W/continued/ledger.jsonl $CONTINUES" in continued
    assert "--continues" not in shared


def test_the_cards_a_plan_names_keep_the_cells_rules_however_long_their_names(
    tmp_path: Path,
) -> None:
    names = ["NVIDIA RTX PRO 6000 Blackwell Server Edition", "NVIDIA A100"]
    plan = read_plan(plan_file(tmp_path, card_names=names))

    cell = cell_of(plan, COLAB)

    assert faults_of(cell) == []
    assert all(f'  "{name}"*) ;;' in cell for name in names)


@pytest.mark.parametrize(
    ("platform", "changed", "said"),
    [
        (KAGGLE, {"per_card": 2}, "does not share a card"),
        (MAC, {"per_card": 2}, "does not share a card"),
        (COLAB, {"cards": 2}, "one accelerator"),
        (MAC, {"cards": 2}, "one accelerator"),
        (MAC, {"card_names": ["NVIDIA A100"]}, "no card to name"),
    ],
)
def test_a_plan_a_platform_cannot_run_is_refused(
    tmp_path: Path, platform: Platform, changed: dict[str, object], said: str
) -> None:
    plan = read_plan(plan_file(tmp_path, **changed))

    with pytest.raises(SystemExit, match=said):
        cell_of(plan, platform)


def test_the_cell_is_written_only_at_the_plans_commit(tmp_path: Path) -> None:
    plan, out = plan_file(tmp_path), tmp_path / "cell.sh"

    with pytest.raises(SystemExit, match="the tree is at"):
        main(["--plan", str(plan), "--out", str(out)], head_commit="c" * 40)
    assert not out.exists()

    main(["--plan", str(plan), "--out", str(out), "--platform", "kaggle"], head_commit=COMMIT)
    assert out.exists()
    assert out.with_name("cell-secrets.py").exists()
    assert not out.with_name("cell-release.py").exists()


# What stands in for a machine: each command the cell calls, on PATH. The interpreter is the
# tests' own, so the run itself and the store's archives are the real ones, on a directory.
PYTHON = f"""#!/bin/bash
if [ "$1" = -c ]; then
  case "$2" in
    *'device="cuda"'*) [ -z "${{NO_KERNEL:-}}" ]; exit ;;
    *torch*) [ ! -e "${{ANOTHER_TORCH:-/nowhere}}" ]; exit ;;
  esac
fi
[ "$1" = -I ] && shift
exec {sys.executable} "$@"
"""
STAND_INS = {
    "python": PYTHON,
    "timeout": '#!/bin/bash\necho "timeout $*" >> "$TRACE"\nshift\nexec "$@"\n',
    # It installs the pinned torch over the image's, unless told that the index refuses it.
    "pip": """#!/bin/bash
[ "$1" = list ] && echo "torch 2.14.1"
case "$*" in
  *"install -q torch=="*) echo "pip $*" >> "$TRACE"; [ -z "${TORCH_REFUSED:-}" ] || exit 1
    rm -f "${ANOTHER_TORCH:-/nowhere}" ;;
esac
exit 0
""",
    "hf": "#!/bin/bash\nexit 0\n",
    "nproc": "#!/bin/bash\necho 4\n",
    # It reads its input, as a command that prompts would: the cell's own lines, were they there.
    "nvidia-cuda-mps-control": "#!/bin/bash\ncat > /dev/null\nexit 0\n",
    "nvidia-smi": """#!/bin/bash
case "$*" in
  *"-l "*) while true; do echo "50, 1000"; sleep 1; done ;;
  *"--query-gpu=name "*) echo "${CARD_NAME:-a card}" ;;
  *) echo "${CARD_NAME:-a card}, 16000 MiB" ;;
esac
""",
    # The clone is the scripts the cell calls: the run's own, and stand-ins for the rest.
    "git": """#!/bin/bash
case "$1" in
  clone) mkdir -p emblema/scripts && cp "$STAND_INS"/scripts/* emblema/scripts/ ;;
  rev-parse) echo "$HEAD_COMMIT" ;;
  log) echo "aaaaaaa a commit" ;;
esac
exit 0
""",
    # On the Mac every interpreter is reached through uv: the project's, and the forecaster's.
    "uv": """#!/bin/bash
while [ $# -gt 0 ] && [ "$1" != python ] && [ "$1" != hf ]; do shift; done
# By its path: the cell's own python on PATH is the one that called this.
exec "$STAND_INS/bin/$1" "${@:2}"
""",
}
SCRIPTS = {
    "fleet_chronos2_adapted.py": """
import json, os, sys
kind, arguments = sys.argv[1], sys.argv[2:]
out = arguments[arguments.index("--out") + 1]
label = os.path.basename(out).removesuffix(".csv")
card = os.environ.get("CUDA_VISIBLE_DEVICES")
with open(os.environ["CALLS"], "a") as calls:
    calls.write(json.dumps({"label": label, "card": card, "arguments": arguments}) + "\\n")
if label in os.environ.get("FAILING", "").split():
    sys.exit(3)
if os.environ.get("SLOW"):
    import time
    time.sleep(float(os.environ["SLOW"]))
if kind == "fit":
    os.makedirs(out + "/checkpoint", exist_ok=True)
    open(out + "/fit.json", "w").write("fit " + label)
    open(out + "/checkpoint/model.safetensors", "w").write("x" * 1000)
else:
    fits = arguments[arguments.index("--fits") + 1 : arguments.index("--out")]
    read = [open(fit + "/fit.json").read() for fit in fits]
    if "--cells" in arguments:
        read.append(open(arguments[arguments.index("--cells") + 1]).read())
    os.makedirs(os.path.dirname(out), exist_ok=True)
    open(out, "w").write("; ".join(read))
""",
    "put_archive.py": """
import argparse, os, sys
from pathlib import Path
from emblema.shared.adapters.storage.local_directory import LocalDirectoryArtifactStore
from emblema.shared.kernel.retention import Retention
from scripts.put_archive import archived, files_of
parser = argparse.ArgumentParser()
parser.add_argument("--root", type=Path)
parser.add_argument("paths", nargs="+")
parser.add_argument("--exclude", nargs="*", default=[])
a = parser.parse_args()
data = archived(a.root, files_of(a.root, a.paths, a.exclude))
ref = LocalDirectoryArtifactStore(Path(os.environ["STORE"])).put(data, Retention.TRANSIENT)
print(ref.key, ref.checksum)
""",
    "fetch_published.py": """
import os, sys
from pathlib import Path
from emblema.shared.adapters.storage.local_directory import LocalDirectoryArtifactStore
from scripts.fetch_published import fetch_archive, transient
store = LocalDirectoryArtifactStore(Path(os.environ["STORE"]))
refused_once = Path(os.environ["CALLS"] + ".refused")
if sys.argv[1] == "archive":
    with open(os.environ["CALLS"] + ".fetched", "a") as fetched:
        fetched.write(sys.argv[2] + "\\n")
if sys.argv[1] == "holds":
    print("yes" if store.exists(transient(sys.argv[2])) else "no")
elif sys.argv[2] in os.environ.get("REFUSED", "").split():
    sys.exit("refused")
elif sys.argv[2] in os.environ.get("REFUSED_ONCE", "").split() and not refused_once.exists():
    refused_once.write_text(sys.argv[2])
    sys.exit("refused once")
elif sys.argv[2] == os.environ["INPUTS"]:
    Path(sys.argv[3]).mkdir(parents=True, exist_ok=True)
else:
    fetch_archive(store, sys.argv[2], Path(sys.argv[3]))
""",
}


class Rented:
    """A machine of a platform, its commands stand-ins, with a store and a drive that outlive it."""

    def __init__(self, tmp_path: Path, platform: Platform = COLAB) -> None:
        self.tmp, self.platform = tmp_path, platform
        self.store, self.calls = tmp_path / "store", tmp_path / "calls.txt"
        stand_ins = tmp_path / "stand-ins"
        (stand_ins / "bin").mkdir(parents=True)
        (stand_ins / "scripts").mkdir()
        for name, text in STAND_INS.items():
            (stand_ins / "bin" / name).write_text(text)
            (stand_ins / "bin" / name).chmod(0o755)
        for name, text in SCRIPTS.items():
            (stand_ins / "scripts" / name).write_text(text)
        for own in (
            "__init__.py",
            "adaptation_run.py",
            "adaptation_pieces.py",
            "adaptation_kept.py",
        ):
            shutil.copy(REPO / "scripts" / own, stand_ins / "scripts")
        self.environment = {
            **os.environ,
            "PATH": f"{stand_ins / 'bin'}:{os.environ['PATH']}",
            "STAND_INS": str(stand_ins),
            "STORE": str(self.store),
            "CALLS": str(self.calls),
            "TRACE": str(tmp_path / "trace.txt"),
            "INPUTS": INPUTS,
            "HEAD_COMMIT": COMMIT,
            # The stand-ins of the store's scripts import the repository's own.
            "PYTHONPATH": str(REPO),
            "CAFFEINATED": "1",
        }

    def run(self, machine: str = "one", plan: str = "plan", **changed: object) -> str:
        """Run the plan's cell on a machine of this name; what the cell printed."""
        cell = cell_of(read_plan(plan_file(self.tmp / plan, **changed)), self.platform)
        root = self.tmp / machine
        (root / "drive").mkdir(parents=True, exist_ok=True)
        if self.platform.hosted:
            # The Mac's tree is the checkout: the scripts are where the cell starts.
            shutil.copytree(self.tmp / "stand-ins/scripts", root / "scripts", dirs_exist_ok=True)
        elif not (root / "drive/MyDrive").exists():
            # One drive, whichever machine mounts it.
            (self.tmp / "MyDrive").mkdir(exist_ok=True)
            (root / "drive/MyDrive").symlink_to(self.tmp / "MyDrive")
        self.calls.unlink(missing_ok=True)
        Path(str(self.calls) + ".fetched").unlink(missing_ok=True)
        script = cell.split("\n", 1)[1] if cell.startswith("%%bash") else cell
        done = subprocess.run(
            ["/bin/bash" if self.platform.hosted else "bash"],
            input=script,
            env={**self.environment, "CELL_ROOT": str(root), "CELL_WORK": str(root / "working")},
            text=True,
            capture_output=True,
            timeout=60,
            check=False,
        )
        assert done.returncode == 0, done.stderr
        return done.stdout + done.stderr

    def called(self) -> list[dict[str, Any]]:  # Any: the stand-in's own record, from JSON
        if not self.calls.exists():
            return []
        return [json.loads(line) for line in self.calls.read_text().splitlines()]

    def trace(self) -> str:
        trace = self.tmp / "trace.txt"
        return trace.read_text() if trace.exists() else ""

    def labels(self) -> list[str]:
        return sorted(str(call["label"]) for call in self.called())

    def fetched(self) -> list[str]:
        """The archives the cell asked for since the run began, in order."""
        said = Path(str(self.calls) + ".fetched")
        return said.read_text().split() if said.exists() else []

    def work(self, machine: str = "one") -> Path:
        if self.platform is COLAB:
            return self.tmp / "MyDrive" / "run"
        if self.platform is KAGGLE:
            return self.tmp / machine / "working" / "run"
        return self.tmp / machine / "data" / "report" / "run"


def test_the_whole_cell_runs_every_piece_and_leaves_a_run_to_read_back(tmp_path: Path) -> None:
    machine = Rented(tmp_path)

    said = machine.run(per_card=2)

    assert machine.labels() == ["a1", "a2", "f1", "f2"]
    work = machine.work()
    assert "4 of 4 pieces published, 0 running" in said
    assert "=== not published: none" in said
    # What the cell printed is kept beside the ledger, from its first line to the manifest's key.
    log = (work / "cell.log").read_text()
    assert all(line in log for line in ("aaaaaaa a commit", "MPS: started", "took "))
    manifest = (work / "manifest.txt").read_text().split()[1].removeprefix("sha256:")
    assert log.rstrip().endswith(f"sha256:{manifest}")
    # The drive holds the record and the logs, no product.
    assert not (work / "answers").exists()
    assert not (work / "fits").exists()
    assert (tmp_path / "one/out/run/answers/a1.csv").read_text() == "fit f1; fit f2"
    # The whole run reads back from the manifest alone.
    lines = fetch_run(LocalDirectoryArtifactStore(machine.store), manifest, tmp_path / "back")
    assert len(lines) == 4
    assert (tmp_path / "back/answers/a2.csv").read_text() == "fit f2"
    assert (tmp_path / "back/fits/f1/fit.json").read_text() == "fit f1"
    assert not list((tmp_path / "back").rglob("model.safetensors"))
    record = json.loads((tmp_path / "back/run.json").read_text())
    assert (record["name"], record["commit"], record["platform"]) == ("run", COMMIT, "colab")
    assert record["left"] == []
    assert record["products_kept_until"] is not None
    assert (tmp_path / "back/logs/f1.log").exists()
    assert (tmp_path / "back/fits.txt").exists()


def test_a_run_that_lays_the_answers_cells_beside_its_inputs_fits_nothing_again(
    tmp_path: Path,
) -> None:
    machine = Rented(tmp_path)
    store = LocalDirectoryArtifactStore(machine.store)

    def archive(name: str, files: dict[str, str]) -> str:
        root = tmp_path / "archives" / name
        for path, text in files.items():
            (root / path).parent.mkdir(parents=True, exist_ok=True)
            (root / path).write_text(text)
        ref = store.put(archived(root, files_of(root, sorted(files))), Retention.TRANSIENT)
        return str(ref.checksum).removeprefix("sha256:")

    first = archive("first", {"h/x.csv": "h", "cells/c.csv": "old"})
    cells = archive("cells", {"cells/c.csv": "opened", "cells/later.csv": "later"})
    answer = "a1 answer --cells @IN@/cells/c.csv --fits @OUT@/fits/f1 --out @OUT@/answers/a1.csv"
    said = machine.run("one", plan="first", inputs=[first], answers=())
    assert (machine.labels(), "=== not published: none" in said) == (["f1", "f2"], True)

    # The machine is gone; the next run lays the cells over the same inputs, in the plan's order.
    shutil.rmtree(tmp_path / "one")
    said = machine.run("two", plan="second", inputs=[first, cells], answers=(answer,))

    assert machine.labels() == ["a1"]
    assert "=== not published: none" in said
    assert (tmp_path / "two/out/run/answers/a1.csv").read_text() == "fit f1; opened"
    record = json.loads((machine.work() / "run.json").read_text())
    assert record["archives"] == f"{first} {cells}"
    # An archive laid over a file the fits read makes them others, and they run again; the
    # stand-ins make the same products, so the answer made from them stands.
    over = archive("over", {"h/x.csv": "h, laid over"})
    machine.run("two", plan="third", inputs=[first, cells, over], answers=(answer,))
    assert machine.labels() == ["f1", "f2"]
    # Each list of archives is laid apart: a run of the first alone sees nothing the others laid.
    machine.run("two", plan="fourth", inputs=[first], answers=())
    laid = sorted(p.name for p in (tmp_path / "two/inputs").iterdir())
    assert laid == sorted([first, place_of((first, cells)), place_of((first, cells, over))])
    assert not (tmp_path / "two/inputs" / first / "cells/later.csv").exists()


def test_inputs_are_laid_whole_and_apart_and_a_run_that_cannot_lay_them_runs_nothing(
    tmp_path: Path,
) -> None:
    machine = Rented(tmp_path)
    store = LocalDirectoryArtifactStore(machine.store)
    digests = []
    # The fits read h; the second archive lays what no fit reads.
    for name, text in (("h", "h"), ("c", "c")):
        root = tmp_path / "archives" / name
        (root / name).mkdir(parents=True)
        (root / name / "x.csv").write_text(text)
        ref = store.put(archived(root, files_of(root, [name])), Retention.TRANSIENT)
        digests.append(str(ref.checksum).removeprefix("sha256:"))
    machine.environment["REFUSED_ONCE"] = digests[1]

    said = machine.run("one", inputs=digests, answers=())

    # The second attempt goes on from the archive the first did not lay.
    assert "inputs attempt 1 did not finish" in said
    assert machine.fetched() == [digests[0], digests[1], digests[1]]
    assert machine.labels() == ["f1", "f2"]
    inputs = tmp_path / "one/inputs"
    laid = inputs / place_of(tuple(digests))
    assert sorted(p.name for p in inputs.iterdir()) == [laid.name]
    assert sorted(p.name for p in laid.iterdir()) == ["c", "h"]
    # A file no archive holds, left among the inputs the fits read, is gone before the next run
    # of the same plan on this machine reads them: the fits stand.
    (laid / "h/.DS_Store").write_text("left by another program")
    machine.run("one", inputs=digests, answers=())
    assert machine.labels() == []
    assert not (laid / "h/.DS_Store").exists()
    # An archive that cannot be fetched at all: the cell says so, starts no run, and leaves the
    # inputs an earlier run laid as they lie.
    machine.environment["REFUSED"] = digests[1]
    said = machine.run("one", plan="refused", name="refused", inputs=digests, answers=())
    assert "inputs not fetched" in said
    assert "=== not published" not in said
    assert machine.labels() == []
    assert sorted(p.name for p in laid.iterdir()) == ["c", "h"]
    assert sorted(p.name for p in inputs.iterdir()) == [laid.name]


def test_a_machine_taken_away_costs_no_fit_the_store_holds(tmp_path: Path) -> None:
    machine = Rented(tmp_path)
    machine.environment["FAILING"] = "a1"
    said = machine.run("one")
    assert "=== not published: a1" in said
    del machine.environment["FAILING"]

    # Another machine mounts the same drive; the first one's disk is gone.
    shutil.rmtree(tmp_path / "one")
    said = machine.run("two")

    assert machine.labels() == ["a1"]
    assert "=== not published: none" in said
    assert (tmp_path / "two/out/run/answers/a1.csv").read_text() == "fit f1; fit f2"


def test_a_rented_machine_whose_image_brings_another_torch_installs_the_pinned_one(
    tmp_path: Path,
) -> None:
    machine = Rented(tmp_path)
    image = tmp_path / "image-torch"
    image.touch()
    machine.environment["ANOTHER_TORCH"] = str(image)

    said = machine.run()

    assert not image.exists()
    assert f"pip install -q torch=={TORCH} --index-url {TORCH_INDEX['colab']}" in machine.trace()
    assert "nothing is fitted" not in said
    assert machine.labels() == ["a1", "a2", "f1", "f2"]


def test_a_torch_that_runs_no_kernel_on_the_card_fits_nothing(tmp_path: Path) -> None:
    machine = Rented(tmp_path)
    machine.environment["NO_KERNEL"] = "1"

    said = machine.run()

    assert machine.called() == []
    assert f"torch {TORCH} runs no kernel on this card: nothing is fitted" in said


def test_a_card_the_plan_does_not_name_fits_nothing(tmp_path: Path) -> None:
    machine = Rented(tmp_path)
    machine.environment["CARD_NAME"] = "NVIDIA L4"

    said = machine.run(card_names=["NVIDIA RTX PRO 6000", "NVIDIA A100"])

    assert machine.called() == []
    assert "the card NVIDIA L4 is not one the plan names: nothing is fitted" in said
    # Nothing of the forecaster is installed on a card it would not run on.
    assert "chronos-forecasting" not in machine.trace()


def test_a_card_the_plan_names_by_its_start_fits_as_without_the_names(tmp_path: Path) -> None:
    machine = Rented(tmp_path)
    machine.environment["CARD_NAME"] = "NVIDIA A100-SXM4-80GB"

    said = machine.run(card_names=["NVIDIA RTX PRO 6000", "NVIDIA A100"])

    assert "nothing is fitted" not in said
    assert machine.labels() == ["a1", "a2", "f1", "f2"]


def test_a_cell_that_ends_early_still_leaves_why(tmp_path: Path) -> None:
    machine = Rented(tmp_path)
    image = tmp_path / "image-torch"
    image.touch()
    machine.environment["ANOTHER_TORCH"] = str(image)
    machine.environment["TORCH_REFUSED"] = "1"

    said = machine.run()

    assert "torch install attempt 3 did not finish" in said

    assert machine.called() == []
    assert "torch is not 2.14.1: nothing is fitted" in said
    work = machine.work()
    assert "nothing is fitted" in (work / "cell.log").read_text()
    assert not (work / "ledger.jsonl").exists()
    # The record of a run that fitted nothing is still handed over.
    assert (work / "manifest.txt").exists()


def test_a_run_goes_on_from_another_runs_manifest_on_another_platform(tmp_path: Path) -> None:
    first = Rented(tmp_path)
    first.environment["FAILING"] = "a2"
    first.run()
    manifest = (first.work() / "manifest.txt").read_text().split()[1].removeprefix("sha256:")

    second = Rented(tmp_path / "elsewhere", KAGGLE)
    second.environment["STORE"] = str(first.store)
    said = second.run(continues=manifest, cards=2)

    assert second.labels() == ["a2"]
    assert "=== not published: none" in said
    ledger = (second.work() / "ledger.jsonl").read_text().splitlines()
    assert json.loads(ledger[0])["continues"] == manifest


def test_on_several_cards_each_piece_keeps_to_one_and_none_starts_past_the_cutoff(
    tmp_path: Path,
) -> None:
    machine = Rented(tmp_path, KAGGLE)

    machine.run(cards=2)

    assert {call["card"] for call in machine.called()} == {"0", "1"}

    late = Rented(tmp_path / "late", KAGGLE)
    late.environment["SESSION_SECONDS"] = "0"
    said = late.run(cards=2)
    assert late.called() == []
    assert "not started: past the cutoff" in said
    # Where a session ends at a set hour, the manifest's attempts are kept short.
    assert "timeout 300 python scripts/put_archive.py" in late.trace()


def test_the_macs_cell_runs_in_its_own_tree_and_lays_nothing_outside_the_runs_directory(
    tmp_path: Path,
) -> None:
    machine = Rented(tmp_path, MAC)

    said = machine.run()

    assert machine.labels() == ["a1", "a2", "f1", "f2"]
    assert "=== not published: none" in said
    work = machine.work()
    assert (work / "out/run/answers/a1.csv").read_text() == "fit f1; fit f2"
    assert (work / "manifest.txt").exists()
    assert (work / "cell.log").exists()
    assert sorted(p.name for p in (tmp_path / "one").iterdir()) == ["data", "drive", "scripts"]
    assert all(call["arguments"][-2:] == ["--device", "mps"] for call in machine.called())


def test_ending_the_runs_process_ends_its_pieces_and_the_cell_still_hands_over_its_record(
    tmp_path: Path,
) -> None:
    machine = Rented(tmp_path)
    machine.environment["SLOW"] = "60"
    said: list[str] = []
    cell = threading.Thread(target=lambda: said.append(machine.run(per_card=2)))
    cell.start()
    until = time.monotonic() + 30
    while len(machine.called()) < 2 and time.monotonic() < until:
        time.sleep(0.1)

    # As whoever wants the card back would: the run's own process is told to end.
    asked = subprocess.run(
        ["pkill", "-TERM", "-f", f"adaptation_run.py --name run .*{tmp_path}"], check=False
    )
    cell.join(timeout=60)

    assert asked.returncode == 0
    assert not cell.is_alive()
    assert "=== not published: f1 f2 a1 a2" in said[0]
    assert "the run ended with 1" in said[0]
    assert machine.labels() == ["f1", "f2"]
    assert (machine.work() / "manifest.txt").exists()
    still = subprocess.run(
        ["pgrep", "-f", f"fleet_chronos2_adapted.py .*{tmp_path}"], check=False, capture_output=True
    )
    assert still.stdout == b""
