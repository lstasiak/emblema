"""A process's marks of where it could go on from, and the points a run lays back."""

import os
from pathlib import Path

import pytest

from scripts.adaptation_kept import MARK, Kept, Mark, lineage, marks


def mark(step: int, line: str = "a", earlier: tuple[int, ...] = ()) -> Mark:
    points = (*(f"checkpoint-{s}" for s in earlier), f"checkpoint-{step}")
    return Mark(
        lineage=line,
        step=step,
        keep=("fit.json", f"checkpoint-{step}"),
        needs=("fit.json", *points),
        machine={"device": "cuda"},
    )


def kept(
    step: int, line: str = "a", command: str = "c1", earlier: tuple[int, ...] = ()
) -> dict[str, object]:
    m = mark(step, line, earlier)
    return {
        "label": "f1",
        "event": "kept",
        "command": command,
        "lineage": line,
        "step": step,
        "reference": f"ref-{line}-{step}",
        "keep": list(m.keep),
        "needs": list(m.needs),
    }


def test_a_mark_is_read_back_as_written(tmp_path: Path) -> None:
    (tmp_path / "checkpoint-16").mkdir()
    written = mark(16).write(tmp_path / "checkpoint-16")
    assert written == tmp_path / "checkpoint-16" / MARK
    assert Mark.read(written) == mark(16)


def test_a_mark_is_there_only_once_whole_as_a_rename_puts_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def cut(*_: object) -> None:
        raise OSError("the machine went away")

    monkeypatch.setattr(os, "replace", cut)
    with pytest.raises(OSError, match="went away"):
        mark(16).write(tmp_path)
    assert not (tmp_path / MARK).exists()


@pytest.mark.parametrize(
    ("lineage_", "step", "keep", "needs", "said"),
    [
        ("", 1, ("a",), ("a",), "no point"),
        ("a", -1, ("a",), ("a",), "no point"),
        ("a", 1, (), ("a",), "no point"),
        ("a", 1, ("b",), ("a",), "no point"),
        ("a", 1, ("../a",), ("../a",), "outside the product"),
        ("a", 1, ("/a",), ("/a",), "outside the product"),
    ],
)
def test_a_point_that_keeps_nothing_or_reaches_outside_its_product_is_refused(
    lineage_: str, step: int, keep: tuple[str, ...], needs: tuple[str, ...], said: str
) -> None:
    with pytest.raises(ValueError, match=said):
        Mark(lineage=lineage_, step=step, keep=keep, needs=needs)


def test_a_products_marks_come_by_step_and_a_file_that_is_no_mark_is_named(tmp_path: Path) -> None:
    for step in (32, 16):
        (tmp_path / f"checkpoint-{step}").mkdir()
        mark(step).write(tmp_path / f"checkpoint-{step}")
    (tmp_path / "checkpoint-48").mkdir()
    (tmp_path / "checkpoint-48" / MARK).write_text('{"lineage": "a"')
    (tmp_path / "checkpoint-64").mkdir()
    (tmp_path / "checkpoint-64" / (MARK + ".part")).write_text("{}")
    found, broken = marks(tmp_path)
    assert [m.step for m in found] == [16, 32]
    assert broken == [tmp_path / "checkpoint-48" / MARK]


def test_the_way_on_is_the_last_line_kept_under_the_command_since_the_last_publication() -> None:
    events: list[dict[str, object]] = [
        kept(16, "old"),
        {"label": "f1", "event": "published", "reference": "r"},
        kept(16, "a"),
        kept(32, "a", earlier=(16,)),
        kept(16, "b"),  # a fresh start: a line of its own
        kept(32, "b", earlier=(16,)),
        kept(48, "c", command="c2"),  # another command's
        {**kept(64, "z"), "label": "f2"},  # another piece's
    ]
    assert [(k.lineage, k.step) for k in lineage(events, "f1", "c1")] == [("b", 16), ("b", 32)]
    assert lineage(events, "f1", "c3") == []
    # A piece published has no way on until it keeps a point again.
    assert lineage(events[:2], "f1", "c1") == []


def test_a_point_kept_again_stands_for_the_earlier_and_points_come_by_step() -> None:
    again = {**kept(16), "reference": "again"}
    points = lineage([kept(32, earlier=(16,)), kept(16), again], "f1", "c1")
    assert [(k.step, k.reference) for k in points] == [(16, "again"), (32, "ref-a-32")]


def test_a_line_that_is_no_kept_line_is_refused() -> None:
    with pytest.raises(ValueError, match="no kept line"):
        Kept.of({**kept(16), "keep": "fit.json"})
