"""Write the cell that fine-tunes the published forecaster and answers cells with each fit.

The cell is a start-up and one process. The start-up has the plan's commit — cloned and installed
on a rented machine, checked to be the tree's own on the Mac — and fetches the inputs, the hourly
means and the cells, which no publication holds, as the transient archives ``put_archive.py``
wrote, and the forecaster's weights once, under a limit; no piece's process then needs the
network. The archives are laid in the plan's order into one directory: a run that goes on with
the answers' cells, made after the fits, lays them beside the fits' inputs, and the fits stand,
since a piece is known by the inputs it names (``adaptation_pieces.py``). The process is
``adaptation_run.py``: it runs the plan's pieces, the fits and then the answers, several at
once, puts each piece's product in the artifact store as it ends and keeps a ledger of where
each is. Where the cell's work directory outlives the machine (Colab's mounted drive, the Mac) a
machine taken away mid-run costs the pieces then running and no other: the cell run again runs
what the ledger does not show as published. Where it does not (Kaggle, whose session must end
by itself to keep its output) the run names its
ledger in the store each time a piece is published, and a plan goes on from it with
``continues``.

A piece is ``label command arguments...`` (``adaptation_pieces.py``), the command ``fit`` or
``answer`` of ``fleet_chronos2_adapted.py``: ``@IN@`` stands for the inputs, ``@OUT@`` for the
products' directory on the machine's own disk. A piece names its product once,
``--out @OUT@/fits/<label>`` or ``--out @OUT@/answers/<file>``, and reads other pieces' products
by naming them (``--fits @OUT@/fits/<label> ...``).

Everything the cell prints is also kept in its work directory, and at its end the ledger, the
logs and the run's record go to the store as the run's manifest, whose key is printed and
written beside them: ``fetch_published.py run`` reads the whole run back from it. Every network
step runs under a limit and the cell never exits non-zero.

The plan:

    name = "emblema-adaptation"    # the directory of the run's record
    commit = "<40 hex>"            # the tree the pieces run at, on the remote
    inputs = "<digest>"            # put_archive.py's archive of the inputs, or several in a list
    per_card = 3                   # pieces sharing a card (Colab, under CUDA MPS)
    cards = 2                      # optional: the cards the pieces are dealt over (Kaggle)
    fits = "fits.txt"              # one piece a line
    answers = "answers.txt"        # the same, run after the fits
    continues = "<digest>"         # optional: the manifest or ledger of the run to go on from
    kept_days = 7                  # optional: how long the store keeps a transient archive
    card_names = ["NVIDIA A100"]   # optional: the cards it fits on, by the start of their names

    uv run scripts/adaptation_cell.py --plan plan.toml --out cell.sh [--platform kaggle|mac]
"""

import argparse
import hashlib
import re
import subprocess
import sys
import tomllib
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

# Run from anywhere: the sibling script modules live in this directory's package at the root.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.adaptation_pieces import LABEL, Piece, pieces_of  # noqa: E402
from scripts.cell_parts import (  # noqa: E402
    COLAB,
    LONGEST_LINE,
    MPS,
    PLATFORMS,
    Platform,
    cutoff_line,
    heredoc,
    logged,
    monitors,
    write_cells,
)
from scripts.forecaster_pins import FORECASTER, TORCH  # noqa: E402

COMMIT = re.compile(r"[0-9a-f]{40}")
DIGEST = re.compile(r"[0-9a-f]{64}")
# A card's name goes into the cell's shell as a pattern: nothing in it may mean more to the shell.
CARD_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9 ._-]*")
# A product leaves out a full model's weights and the optimiser's states; the adapters, a few MB a
# checkpoint, go to the store, so that a fit can be answered again without being run again. The
# points a running fit keeps to go on from carry its whole state, each an archive of its own.
WEIGHTS = ("*/model.safetensors", "*.bin", "*.pt", "*.pth")
# A rented machine whose image brings another torch than the pinned installs it, from
# the build its card and driver run: CUDA 13.0 on Colab, the build the fits ran, whose Blackwell
# card no older build has kernels for; CUDA 12.6 on Kaggle, whose driver is built for 12.8 and
# whose T4 the newer build still serves (the release has no 12.8 build). Under another torch, or
# one that cannot run a kernel on the card, the cell fits nothing, so that no card-hour is spent
# on fits a reading would refuse.
TORCH_INDEX = {
    "colab": "https://download.pytorch.org/whl/cu130",
    "kaggle": "https://download.pytorch.org/whl/cu126",
}
# Two to a line, so the cell's lines stay within what its lint allows.
_FORECASTER_LINES = " \\\n    ".join(
    " ".join(FORECASTER[n : n + 2]) for n in range(0, len(FORECASTER), 2)
)
_PINS = (*FORECASTER, f"torch=={TORCH}")
# The commands of the fine-tuning script a run can keep the products of.
KINDS = ("fit", "answer")
# How long the store keeps a transient archive, unless the plan knows its rule to be another.
KEPT_DAYS = 7
_ISOLATED_LINES = " \\\n  ".join(
    " ".join(f"--with {pin}" for pin in _PINS[n : n + 2]) for n in range(0, len(_PINS), 2)
)


@dataclass(frozen=True, kw_only=True)
class AdaptationPlan:
    """All a cell states.

    Attributes:
        name: The directory the cell keeps its record in.
        commit: The commit the pieces run at.
        inputs: The digests of the inputs' archives, laid in this order.
        per_card: How many pieces share a card at once.
        cards: The cards the pieces are dealt over.
        fits: The fits, in the order they are started.
        answers: The answers, run after every fit.
        continues: The archive holding the ledger of the run this one goes on from, or nothing.
        kept_days: How long the store keeps a transient archive.
        card_names: The cards a rented machine may fit on, each by the start of its name, or
            none where any card will do.
    """

    name: str
    commit: str
    inputs: tuple[str, ...]
    per_card: int
    cards: int
    fits: tuple[Piece, ...]
    answers: tuple[Piece, ...]
    continues: str | None = None
    kept_days: int = KEPT_DAYS
    card_names: tuple[str, ...] = ()


def read_plan(path: Path) -> AdaptationPlan:
    """The plan at ``path``, its files read relative to it.

    Raises:
        SystemExit: If the commit, a digest or the name is malformed; no archive of inputs is
            named, or one is named twice; nothing is fitted; a count is under one; a piece is
            not one a run can keep (``adaptation_pieces.pieces_of``) or runs another command
            than a fit or an answer; a fit tunes every weight, whose product without its
            weights no machine could answer; or a card is named by more than letters, digits,
            spaces, dots, dashes and underscores.
    """
    plan = tomllib.loads(path.read_text())
    given = plan["inputs"]
    inputs = (given,) if isinstance(given, str) else given
    if not isinstance(inputs, tuple | list) or not all(isinstance(d, str) for d in inputs):
        raise SystemExit("the plan names its inputs by a digest, or by a list of digests")
    inputs = tuple(inputs)
    digests = [*inputs, *([plan["continues"]] if "continues" in plan else [])]
    if (
        COMMIT.fullmatch(plan["commit"]) is None
        or not inputs
        or len(set(inputs)) != len(inputs)
        or any(DIGEST.fullmatch(digest) is None for digest in digests)
    ):
        raise SystemExit("the plan names a commit by its 40 hex, each archive once by its digest")
    if LABEL.fullmatch(plan["name"]) is None:
        raise SystemExit(f"{plan['name']!r} is no plain directory name")
    fits = pieces_of((path.parent / plan["fits"]).read_text())
    answers = pieces_of((path.parent / plan["answers"]).read_text(), fits)
    if not fits:
        raise SystemExit("the plan fits nothing")
    other = [piece.label for piece in (*fits, *answers) if piece.kind not in KINDS]
    if other:
        raise SystemExit(f"{other} are neither of {KINDS}")
    whole = [piece.label for piece in fits if ("--mode", "full") in pairwise(piece.arguments)]
    if whole:
        raise SystemExit(f"{whole} tune every weight: the store keeps adapters, not weights")
    per_card, cards, kept_days = (
        plan.get("per_card", 1),
        plan.get("cards", 1),
        plan.get("kept_days", KEPT_DAYS),
    )
    if min(per_card, cards, kept_days) < 1:
        raise SystemExit("a card holds at least one piece, a run at least one card, a day at least")
    card_names = tuple(plan.get("card_names", ()))
    if not all(isinstance(n, str) and CARD_NAME.fullmatch(n) for n in card_names):
        raise SystemExit(f"{list(card_names)}: a card is named by letters, digits, spaces, .-_")
    return AdaptationPlan(
        name=plan["name"],
        commit=plan["commit"],
        inputs=inputs,
        per_card=per_card,
        cards=cards,
        fits=fits,
        answers=answers,
        continues=plan.get("continues"),
        kept_days=kept_days,
        card_names=card_names,
    )


def wrapped(piece: str) -> list[str]:
    """A piece over lines a notebook shows whole, each but the last ending in a backslash."""
    lines = [""]
    for word in piece.split():
        if lines[-1] and len(lines[-1]) + len(word) + 3 > LONGEST_LINE:
            lines.append("")
        lines[-1] = f"{lines[-1]} {word}".lstrip()
    return [f"{line} \\" for line in lines[:-1]] + lines[-1:]


def _written(pieces: Sequence[Piece]) -> list[str]:
    return [
        line
        for piece in pieces
        for line in wrapped(" ".join((piece.label, piece.kind, *piece.arguments)))
    ]


def place_of(inputs: Sequence[str]) -> str:
    """The directory the inputs are laid in: one archive's digest, or a digest of several."""
    if len(inputs) == 1:
        return inputs[0]
    return hashlib.sha256(" ".join(inputs).encode()).hexdigest()


def cell_of(plan: AdaptationPlan, platform: Platform = COLAB) -> str:
    """The cell's text.

    Raises:
        SystemExit: If the plan shares a card where that is not done, names several cards
            where the machine has one or where one card is shared by all, or names the cards
            of a machine that is not rented.
    """
    if plan.per_card > 1 and not platform.shares_by_mps:
        raise SystemExit(f"{platform.name} does not share a card under MPS: per_card must be 1")
    if plan.cards > 1 and not platform.needs_cards:
        raise SystemExit(f"{platform.name} runs on one accelerator: cards must be 1")
    if plan.card_names and platform.hosted:
        raise SystemExit(f"{platform.name} is not rented: it has no card to name")
    start, stop, utilisation = monitors(platform, every=30)
    # On a machine of several cards each piece keeps to one; elsewhere a piece sees what is there.
    cards = plan.cards if platform.needs_cards else 0
    continued = _CONTINUED.replace("@CONTINUES@", plan.continues) if plan.continues else ""
    # What a rented machine clones beside is the Mac's own tree: nothing is laid in it but
    # under the run's directory, which the tree does not track.
    scratch = "$W" if platform.hosted else "$ROOT"
    work = (
        _WORK.replace("@NAME@", plan.name)
        .replace("@PLATFORM@", platform.name)
        .replace("@DEVICE@", platform.device)
        .replace("@WORKERS@", str(plan.per_card * max(cards, 1)))
        .replace("@CARDS@", str(cards))
        .replace("@KEPT_DAYS@", str(plan.kept_days))
        .replace("@CONTINUES@", _GOES_ON if continued else "")
        .replace("@MONITOR@", start.strip("\n"))
        .replace("@STOP@", stop)
        .replace("@UTILISATION@", utilisation.strip("\n"))
        .replace("@WEIGHTS@", " ".join(f"'{glob}'" for glob in WEIGHTS))
        .replace("@SCRATCH@", scratch)
    )
    forecaster = (
        _ISOLATED.replace("@WITH@", _ISOLATED_LINES)
        if platform.hosted
        else _INSTALLED.replace("@FORECASTER@", _FORECASTER_LINES)
        .replace("@TORCH@", TORCH)
        .replace("@TORCH_INDEX@", TORCH_INDEX[platform.name])
    )
    # A card a line: a name may be long, and a line of the cell is not.
    arms = "\n".join(f'  "{name}"*) ;;' for name in plan.card_names)
    guard = _CARD.replace("@ARMS@", arms) if plan.card_names else ""
    parts = [
        guard,
        forecaster,
        _INPUTS.replace("@INPUTS@", "".join(f"\n{digest}" for digest in plan.inputs))
        .replace("@PLACE@", place_of(plan.inputs))
        .replace("@SCRATCH@", scratch),
        continued,
        heredoc("fits", _written(plan.fits)),
        heredoc("answers", _written(plan.answers)),
        MPS if plan.per_card > 1 else "",
        work,
    ]
    return logged(
        platform,
        title="Fine-tune the forecaster.",
        name=plan.name,
        commit=plan.commit,
        extras="",
        first=cutoff_line(platform),
        work="\n".join(part.strip("\n") for part in parts if part),
        after=_MANIFEST.strip("\n"),
    )


def main(argv: Sequence[str] | None = None, *, head_commit: str | None = None) -> None:
    """Write the plan's cell, if the tree stands at the plan's commit and the cell is sound.

    Raises:
        SystemExit: If the tree is at another commit or the cell breaks its own rules.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--platform", choices=sorted(PLATFORMS), default=COLAB.name)
    arguments = parser.parse_args(argv)
    plan = read_plan(arguments.plan)
    at = head_commit or subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if at != plan.commit:
        raise SystemExit(f"the tree is at {at}, the plan at {plan.commit}")
    platform = PLATFORMS[arguments.platform]
    cell = cell_of(plan, platform)
    written = write_cells(arguments.out, cell, platform)
    names = ", ".join(map(str, written))
    print(f"{names}: {len(cell.splitlines())} lines, {len(plan.fits)} fits")


# A rented machine may be handed another card than the one asked for, and a fit kept elsewhere
# goes on on any card of its precision: the plan's cards are held to before the forecaster or
# torch is installed.
_CARD = r"""
CARD=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
case "$CARD" in
@ARMS@
  *) echo "the card $CARD is not one the plan names: nothing is fitted"; exit 0 ;;
esac
"""

# A rented machine: the forecaster's packages into the image's own Python, and the torch the
# fits compared ran where the image brings another.
_INSTALLED = r"""
FRUN=
GOT=no
for attempt in 1 2 3; do
  if timeout $NET pip install -q @FORECASTER@
  then GOT=yes; break; fi
  echo "forecaster install attempt $attempt did not finish"
done
if [ "$GOT" != yes ]; then echo "forecaster not installed"; exit 0; fi
pip list 2>/dev/null | grep -iE '^(torch|transformers|accelerate|peft|chronos|tqdm)' \
  | tee -a $W/machine.txt
OURS='import sys, torch
sys.exit(torch.__version__.split("+")[0] != "@TORCH@")'
if ! python -c "$OURS"; then
  # The image's vision and audio builds are bound to its torch; nothing here reads them.
  pip uninstall -q -y torchvision torchaudio torchcodec > /dev/null 2>&1
  INDEX=@TORCH_INDEX@
  for attempt in 1 2 3; do
    if timeout $NET_BLOCKS pip install -q torch==@TORCH@ --index-url $INDEX
    then break; fi
    echo "torch install attempt $attempt did not finish"
  done
  pip list 2>/dev/null | grep -iE '^torch ' | sed 's/^/installed: /' \
    | tee -a $W/machine.txt
fi
python -c 'import torch; print("capability", torch.cuda.get_device_capability())' \
  | tee -a $W/machine.txt
if ! python -c "$OURS"
then echo "torch is not @TORCH@: nothing is fitted"; exit 0; fi
# A build without kernels for the card imports, and fails at the first step.
RUNS='import torch; print(float((torch.ones(2, device="cuda") * 2).sum()))'
if ! python -c "$RUNS" > /dev/null
then echo "torch @TORCH@ runs no kernel on this card: nothing is fitted"; exit 0; fi
"""

# The Mac: an environment of the forecaster's own, apart from the project's, built once.
_ISOLATED = r"""
FRUN="uv run --isolated --no-project --python 3.12 \
  @WITH@"
SAY='import chronos, peft, torch; print("torch", torch.__version__)'
GOT=no
for attempt in 1 2 3; do
  if timeout $NET_BLOCKS $FRUN python -c "$SAY" > $T/forecaster.txt
  then GOT=yes; break; fi
  echo "forecaster environment attempt $attempt did not finish"
done
if [ "$GOT" != yes ]; then echo "forecaster not installed"; exit 0; fi
tee -a $W/machine.txt < $T/forecaster.txt
"""

_INPUTS = r"""
I=@SCRATCH@/inputs/@PLACE@
ARCHIVES="@INPUTS@
"
# The archives are laid in the plan's order, a later one over an earlier one, into a
# directory of their own that then takes the inputs' place whole: no file left by
# another run is read as an input, and a run still alive meets old inputs or new ones.
NEW=$I.new.$$
OLD=$I.old.$$
rm -rf "$NEW"
GOT=no
LAID=0
for attempt in 1 2 3; do
  # An attempt goes on from the first archive not laid whole.
  GOT=yes
  N=0
  for A in $ARCHIVES; do
    N=$((N + 1))
    if [ $N -le $LAID ]; then continue; fi
    if ! timeout $NET_BLOCKS python scripts/fetch_published.py archive $A $NEW \
      2>> $W/inputs.log
    then GOT=no; break; fi
    LAID=$N
  done
  if [ "$GOT" = yes ]; then break; fi
  echo "inputs attempt $attempt did not finish (see inputs.log)"
done
if [ "$GOT" != yes ]; then
  rm -rf "$NEW"; tail -3 $W/inputs.log; echo "inputs not fetched"; exit 0
fi
if [ -e "$I" ]; then mv "$I" "$OLD"; fi
mv "$NEW" "$I"
rm -rf "$OLD"
GOT=no
for attempt in 1 2 3; do
  if timeout $NET $FRUN hf download amazon/chronos-2 > /dev/null; then GOT=yes; break; fi
  echo "weights attempt $attempt did not finish"
done
if [ "$GOT" != yes ]; then echo "weights not fetched"; exit 0; fi
export HF_HUB_OFFLINE=1 UV_OFFLINE=1
"""

_CONTINUED = r"""
CONTINUES=@CONTINUES@
GOT=no
for attempt in 1 2 3; do
  if timeout $NET python scripts/fetch_published.py archive $CONTINUES $W/continued \
    2>> $W/inputs.log
  then GOT=yes; break; fi
  echo "earlier run attempt $attempt did not finish (see inputs.log)"
done
if [ "$GOT" != yes ]; then echo "the run to go on from was not fetched"; exit 0; fi
"""

_GOES_ON = " \\\n  --continues $W/continued/ledger.jsonl $CONTINUES"

_WORK = r"""
# Bars redrawn ten times a second fill a log with megabytes; a minute shows the pace.
export TQDM_MININTERVAL=60 TQDM_MAXINTERVAL=60
@MONITOR@
# The products on the machine's own disk, one run's apart from another's.
python scripts/adaptation_run.py --name @NAME@ --commit $C --platform @PLATFORM@ \
  --work $W --out @SCRATCH@/out/@NAME@ --inputs $I --archives $ARCHIVES \
  --stage $W/fits.txt --stage $W/answers.txt \
  --command "$FRUN python -I scripts/fleet_chronos2_adapted.py" \
  --device @DEVICE@ --workers @WORKERS@ --cards @CARDS@ \
  --limit $NET_BLOCKS --kept-days @KEPT_DAYS@ \
  --exclude @WEIGHTS@ \
  ${CUTOFF:+--claim-until $CUTOFF} ${HARD_STOP:+--stop-at $HARD_STOP}@CONTINUES@
echo "the run ended with $?"
@STOP@
if [ -n "${CUDA_MPS_PIPE_DIRECTORY:-}" ]; then echo quit | nvidia-cuda-mps-control; fi
@UTILISATION@
echo "took $(( $(date +%s) - START )) s"
"""

# After the cell's output is whole: what the run left in its work directory, to the store.
# Where a session ends at a set hour, three attempts of five minutes after the ten the run's
# last transfers may take end 25 minutes past the pieces' stop, inside the half hour left.
_MANIFEST = r"""
LIMIT=$NET
if [ -n "$HARD_STOP" ] && [ "$LIMIT" -gt 300 ]; then LIMIT=300; fi
KEPT=
for kept in run.json ledger.jsonl progress.txt cell.log machine.txt smi.csv inputs.log \
  fits.txt answers.txt logs; do
  if [ -e "$W/$kept" ]; then KEPT="$KEPT $kept"; fi
done
GOT=no
for attempt in 1 2 3; do
  # shellcheck disable=SC2086
  if timeout $LIMIT python scripts/put_archive.py --root $W $KEPT > $T/manifest.txt
  then GOT=yes; break; fi
  echo "manifest attempt $attempt did not finish" | tee -a $W/cell.log
done
if [ "$GOT" = yes ]; then
  cp $T/manifest.txt $W/manifest.txt
  { echo "=== the run's manifest (paste back)"; cat $W/manifest.txt; } \
    | tee -a $W/cell.log
else
  echo "manifest not archived: the ledger and the logs are in $W" | tee -a $W/cell.log
fi
"""


if __name__ == "__main__":  # pragma: no cover
    main()
