"""How a fit starts: afresh, going on from the latest whole point, or with only its end to write."""

import json
from pathlib import Path

import pytest

from scripts.adaptation_kept import Mark
from scripts.fleet_chronos2_resume import (
    SEGMENTS,
    STATE,
    Computer,
    decided,
    noted,
    resumable,
    stale,
)

PACKAGES = {"chronos-forecasting": "2.3.2", "torch": "2.14.1"}
CARD = Computer(
    device="cuda",
    card="NVIDIA RTX PRO 6000",
    capability="12.0",
    precision="bf16+tf32",
    packages=PACKAGES,
)


def kept(
    directory: Path, step: int, *, machine: Computer = CARD, line: str = "a", every: int = 16
) -> None:
    """A point as a fit keeps it: its whole state, then its mark."""
    point = directory / f"checkpoint-{step}"
    point.mkdir(parents=True)
    for name in STATE:
        (point / name).write_text(name)
    (directory / "fit.json").write_text("{}")
    earlier = tuple(f"checkpoint-{s}" for s in range(every, step, every))
    Mark(
        lineage=line,
        step=step,
        keep=("fit.json", point.name),
        needs=("fit.json", *earlier, point.name),
        machine=machine.as_mark(),
    ).write(point)


def test_a_fit_with_no_point_starts_afresh(tmp_path: Path) -> None:
    found = decided(tmp_path, steps=64, computer=CARD)
    assert (found.how, found.point, found.step, found.lineage) == ("fresh", None, 0, None)
    assert found.why == "no point kept"


def test_a_fit_goes_on_from_its_latest_point(tmp_path: Path) -> None:
    for step in (16, 32, 48):
        kept(tmp_path, step)
    found = decided(tmp_path, steps=64, computer=CARD)
    assert (found.how, found.point, found.step, found.lineage) == (
        "resume",
        tmp_path / "checkpoint-48",
        48,
        "a",
    )


@pytest.mark.parametrize("lost", ["optimizer.pt", "rng_state.pth", "trainer_state.json"])
def test_a_point_missing_part_of_its_state_is_passed_over(tmp_path: Path, lost: str) -> None:
    for step in (16, 32):
        kept(tmp_path, step)
    (tmp_path / "checkpoint-32" / lost).unlink()
    found = decided(tmp_path, steps=64, computer=CARD)
    assert (found.how, found.step) == ("resume", 16)


def test_a_point_whose_earlier_points_are_gone_is_passed_over(tmp_path: Path) -> None:
    for step in (16, 32, 48):
        kept(tmp_path, step)
    for name in STATE:
        (tmp_path / "checkpoint-16" / name).unlink()
    (tmp_path / "checkpoint-16" / "kept.json").unlink()
    (tmp_path / "checkpoint-16").rmdir()
    found = decided(tmp_path, steps=64, computer=CARD)
    assert (found.how, found.why) == ("fresh", "no whole point kept")


def test_another_card_of_the_same_precision_goes_on(tmp_path: Path) -> None:
    kept(tmp_path, 16)
    a100 = Computer(
        device="cuda",
        card="NVIDIA A100-SXM4-80GB",
        capability="8.0",
        precision="bf16+tf32",
        packages=PACKAGES,
    )
    assert decided(tmp_path, steps=64, computer=a100).how == "resume"


@pytest.mark.parametrize(
    ("here", "said"),
    [
        (
            Computer(
                device="cuda",
                card="Tesla T4",
                capability="7.5",
                precision="fp32",
                packages=PACKAGES,
            ),
            "kept on bf16+tf32, here fp32",
        ),
        (
            Computer(device="cpu", card="cpu", capability="", precision="fp32", packages=PACKAGES),
            "kept on cuda, here cpu",
        ),
        (
            Computer(
                device="cuda",
                card="NVIDIA RTX PRO 6000",
                capability="12.0",
                precision="bf16+tf32",
                packages={**PACKAGES, "torch": "2.15.0"},
            ),
            "kept under",
        ),
    ],
)
def test_a_computer_that_computes_otherwise_refuses_and_says_why(
    tmp_path: Path, here: Computer, said: str
) -> None:
    kept(tmp_path, 16)
    found = decided(tmp_path, steps=64, computer=here)
    assert found.how == "refuse"
    assert said in found.why
    assert "--afresh" in found.why
    assert decided(tmp_path, steps=64, computer=here, afresh=True).how == "fresh"


def test_a_point_at_the_last_step_leaves_only_the_end_to_write(tmp_path: Path) -> None:
    for step in (16, 32):
        kept(tmp_path, step)
    found = decided(tmp_path, steps=32, computer=CARD)
    assert (found.how, found.step) == ("finish", 32)


@pytest.mark.parametrize("lost", ['"packages"', '"precision"'])
def test_a_point_that_names_no_computer_is_refused(tmp_path: Path, lost: str) -> None:
    kept(tmp_path, 16)
    mark = tmp_path / "checkpoint-16" / "kept.json"
    mark.write_text(mark.read_text().replace(lost, '"other"'))
    found = decided(tmp_path, steps=64, computer=CARD)
    assert found.how == "refuse"
    assert "no computer named" in found.why


def test_a_fit_that_keeps_no_point_refuses_where_points_lie_and_starts_afresh_where_none(
    tmp_path: Path,
) -> None:
    assert decided(tmp_path, steps=64, computer=CARD, unkept="on MPS").why == "on MPS"
    kept(tmp_path, 16)
    found = decided(tmp_path, steps=64, computer=CARD, unkept="on MPS")
    assert found.how == "refuse"
    assert "points lie up to step 16, and on MPS" in found.why


def test_asked_afresh_a_fit_starts_afresh_from_any_point(tmp_path: Path) -> None:
    kept(tmp_path, 16)
    found = decided(tmp_path, steps=64, computer=CARD, afresh=True)
    assert (found.how, found.why) == ("fresh", "asked afresh")


def test_a_machine_is_read_back_as_its_point_records_it() -> None:
    assert Computer.of_mark(CARD.as_mark()) == CARD


@pytest.mark.parametrize(
    ("mode", "save_every", "workers", "device", "said"),
    [
        ("full", 16, 0, "cuda", "full fit"),
        ("lora", 0, 0, "cuda", "no adapters on the way"),
        ("lora", 16, 2, "cuda", "loader processes"),
        ("lora", 16, 0, "mps", "MPS"),
    ],
)
def test_a_fit_that_could_not_go_on_exactly_keeps_no_point(
    mode: str, save_every: int, workers: int, device: str, said: str
) -> None:
    why = resumable(mode=mode, save_every=save_every, loader_workers=workers, device=device)
    assert why is not None
    assert said in why


@pytest.mark.parametrize("device", ["cuda", "cuda:0", "cpu"])
def test_a_fit_on_cuda_or_the_processor_keeps_its_points(device: str) -> None:
    assert resumable(mode="lora", save_every=16, loader_workers=0, device=device) is None


def test_the_checkpoints_past_a_point_and_the_final_one_are_stale(
    tmp_path: Path,
) -> None:
    for name in ("checkpoint-16", "checkpoint-32", "checkpoint-48", "checkpoint"):
        (tmp_path / name).mkdir()
    assert stale(tmp_path, 16) == [
        tmp_path / "checkpoint",
        tmp_path / "checkpoint-32",
        tmp_path / "checkpoint-48",
    ]
    assert stale(tmp_path, 48) == [tmp_path / "checkpoint"]


def test_afresh_every_checkpoint_an_earlier_start_left_is_stale_the_final_one_too(
    tmp_path: Path,
) -> None:
    for name in ("checkpoint-16", "checkpoint-32", "checkpoint"):
        (tmp_path / name).mkdir()
    (tmp_path / "fit.json").write_text("{}")
    assert stale(tmp_path, 0) == [
        tmp_path / "checkpoint",
        tmp_path / "checkpoint-16",
        tmp_path / "checkpoint-32",
    ]


def test_each_start_and_end_of_a_fit_is_a_line_of_its_segments(tmp_path: Path) -> None:
    noted(tmp_path, lineage="a", began=0, card="cpu")
    noted(tmp_path, lineage="a", ended=16, seconds=3.5)
    lines = [json.loads(line) for line in (tmp_path / SEGMENTS).read_text().splitlines()]
    assert lines == [
        {"lineage": "a", "began": 0, "card": "cpu"},
        {"lineage": "a", "ended": 16, "seconds": 3.5},
    ]
