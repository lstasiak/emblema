"""The door to the turbines and years held unread opens only behind a merged declaration."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from scripts.fleet_held_out import (
    LOG,
    NOTE,
    SIDECAR,
    HeldUnreadError,
    declared_section,
    digest_of,
    door_for,
    door_needed,
    ever,
    logged,
    main,
    mark,
    months_cut,
    opened,
    opening_of,
    publication_command,
    read_for_a_loss,
    record,
    recorded,
)
from tests.support.held_out_tree import DECLARATION, HEADING, cloned, committed, git


@pytest.fixture
def tree(tmp_path: Path) -> Path:
    return cloned(tmp_path)


@pytest.fixture
def declaration(tree: Path) -> str:
    return committed(tree, "the declaration", {NOTE: DECLARATION})


def test_a_declaration_merged_before_opens_and_is_written_to_the_log_once(
    tree: Path, declaration: str
) -> None:
    opening = opened(declaration, tree=tree)
    again = opened(declaration[:12], tree=tree)

    assert opening.declaration == opening.head == declaration
    assert opening.section == digest_of(declared_section(DECLARATION))
    assert opening.changed == ()
    assert again is opening
    (line,) = (json.loads(line) for line in (tree / LOG).read_text().splitlines())
    assert line["purpose"] == "opened"
    assert (line["declaration"], line["section"]) == (declaration, opening.section)
    assert line["argv"][0]


def test_the_section_runs_from_its_heading_to_the_next_sections() -> None:
    note = f"{DECLARATION}\n## 2026-12-30 — measured: it leads\n\nIt leads.\n"

    assert declared_section(note) == f"{HEADING}\n\n**Question.** Does it lead?\n"
    assert declared_section(DECLARATION) == declared_section(note)
    assert declared_section(note.replace("Does", "Did")) != declared_section(note)


@pytest.mark.parametrize(
    ("note", "count"), [("# The reading\n", 0), (f"{DECLARATION}\n{HEADING} again\n", 2)]
)
def test_a_note_with_no_declaration_or_with_two_is_refused(note: str, count: int) -> None:
    with pytest.raises(HeldUnreadError, match=f"holds {count} declarations, not one"):
        declared_section(note)


def test_what_follows_the_declaration_is_named_and_does_not_close_the_door(
    tree: Path, declaration: str
) -> None:
    measured = f"{DECLARATION}\n## 2026-12-30 — measured: it leads\n\nIt leads.\n"
    head = committed(tree, "a fix", {NOTE: measured, "scripts/reader.py": "fixed\n"}, pushed=False)

    opening = opened(declaration, tree=tree)

    assert (opening.declaration, opening.head) == (declaration, head)
    assert opening.changed == ("scripts/reader.py",)


@pytest.mark.parametrize(
    ("name", "text", "said"),
    [
        ("scripts/new.py", "new\n", r"\?\? scripts/new.py"),
        ("scripts/reader.py", "edited\n", "M scripts/reader.py"),
    ],
)
def test_a_tree_holding_a_change_or_a_file_git_does_not_know_is_refused(
    tree: Path, name: str, text: str, said: str
) -> None:
    declaration = committed(tree, "the declaration", {NOTE: DECLARATION})
    (tree / name).write_text(text)

    with pytest.raises(HeldUnreadError, match=f"holds what no commit does: {said}"):
        opened(declaration, tree=tree)


def test_a_file_git_is_told_to_ignore_does_not_close_the_door(tree: Path, declaration: str) -> None:
    (tree / "data").mkdir()
    (tree / "data" / "cells.csv").write_text("a\n")

    assert opened(declaration, tree=tree).declaration == declaration


def test_a_declaration_the_remotes_main_branch_does_not_hold_is_refused(tree: Path) -> None:
    declaration = committed(tree, "the declaration", {NOTE: DECLARATION}, pushed=False)

    with pytest.raises(HeldUnreadError, match="no ancestor of the remote's main branch"):
        opened(declaration, tree=tree)


def test_a_declaration_the_head_does_not_descend_from_is_refused(tree: Path) -> None:
    first = git(tree, "rev-parse", "HEAD")
    declaration = committed(tree, "the declaration", {NOTE: DECLARATION})
    git(tree, "checkout", "-q", first)

    with pytest.raises(HeldUnreadError, match="no ancestor of the tree's head"):
        opened(declaration, tree=tree)


def test_a_commit_that_only_follows_the_declaration_is_refused(tree: Path) -> None:
    committed(tree, "the declaration", {NOTE: DECLARATION})
    later = committed(tree, "later", {"scripts/reader.py": "later\n"})

    with pytest.raises(HeldUnreadError, match=r"stood before .* name the commit that brought it"):
        opened(later, tree=tree)


def test_a_declaration_edited_after_it_was_merged_is_refused(tree: Path, declaration: str) -> None:
    committed(tree, "an edit", {NOTE: DECLARATION.replace("lead?", "lead by a fifth?")})

    with pytest.raises(HeldUnreadError, match="reads otherwise at the head"):
        opened(declaration, tree=tree)


def test_a_commit_without_the_note_or_a_name_that_is_no_commit_is_refused(tree: Path) -> None:
    first = git(tree, "rev-parse", "HEAD")

    with pytest.raises(HeldUnreadError, match=f"holds no {NOTE}"):
        opened(first, tree=tree)
    with pytest.raises(HeldUnreadError, match="names no commit"):
        opened("0123456789abcdef0123456789abcdef01234567", tree=tree)


def test_a_directory_loads_only_under_the_declaration_it_was_opened_by(
    tree: Path, declaration: str
) -> None:
    opening = opened(declaration, tree=tree)
    hourly = tree / "data" / "hourly"

    assert opening_of(hourly, tree=tree) is None
    mark(hourly, opening)
    assert opening_of(hourly, tree=tree) == opening
    # Marked again under its own declaration it stands; under another it is not made over.
    mark(hourly, opening)
    with pytest.raises(HeldUnreadError, match="opened under another declaration"):
        mark(hourly, replace(opening, section="sha256:0"))
    assert opening_of(hourly, tree=tree) == opening

    (hourly / SIDECAR).write_text(json.dumps({"declaration": declaration, "section": "sha256:0"}))
    with pytest.raises(HeldUnreadError, match="opened under another declaration"):
        opening_of(hourly, tree=tree)
    (hourly / SIDECAR).write_text(json.dumps({"declaration": "f" * 40, "section": "sha256:0"}))
    with pytest.raises(HeldUnreadError, match="names no commit"):
        opening_of(hourly, tree=tree)


def test_the_log_counts_what_was_done_under_a_declaration(tree: Path, declaration: str) -> None:
    opening = opened(declaration, tree=tree)

    assert recorded("read", opening) == 0
    record(opening, {"purpose": "read", "rows": 5})

    assert recorded("read", opening) == 1
    assert recorded("read", replace(opening, declaration="another")) == 0
    assert recorded("opened", opening) == 1
    # Read once whichever commit declared it: the count under any declaration keeps the line.
    assert ever("read", replace(opening, declaration="another").tree) == 1
    assert ever("result", tree) == 0
    assert json.loads((tree / LOG).read_text().splitlines()[-1])["rows"] == 5


def test_the_log_holds_a_value_in_the_last_such_line_of_its_own_declaration(
    tree: Path, declaration: str
) -> None:
    opening = opened(declaration, tree=tree)
    another = replace(opening, declaration="another")
    record(opening, {"purpose": "check", "checks": "first"})
    record(another, {"purpose": "check", "checks": "theirs"})

    assert logged("check", opening, "checks", "first")
    assert not logged("check", opening, "checks", "theirs")
    assert not logged("check", another, "checks", "first")

    record(opening, {"purpose": "check", "checks": "second"})

    assert not logged("check", opening, "checks", "first")


def test_the_check_says_whether_the_door_would_open_and_writes_nothing(
    tree: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    first = git(tree, "rev-parse", "HEAD")
    declaration = committed(tree, "the declaration", {NOTE: DECLARATION})

    main(["check", "--opened-by", declaration], tree=tree)

    assert capsys.readouterr().out.startswith(f"open: the declaration of {declaration[:9]}")
    with pytest.raises(SystemExit, match=r"closed: .* holds no"):
        main(["check", "--opened-by", first], tree=tree)
    assert not (tree / LOG).exists()


def test_a_publication_keeps_the_months_asked_and_cuts_every_other_by_name() -> None:
    units = ["2/2022-12", "2/2023-01", "2/2024-12", "6/2023-02", "6/2025-01"]

    kept, cut = months_cut(units, "2023-01", "2025-01")

    assert kept == ["2/2023-01", "2/2024-12", "6/2023-02"]
    assert cut == ["2/2022-12", "6/2025-01"]
    with pytest.raises(ValueError, match="no month from 2025-02"):
        months_cut(units, "2025-02", "2025-03")


def test_a_turbine_or_a_month_held_unread_is_published_behind_the_door_alone() -> None:
    held = ["2", "6"]

    assert door_needed(["1"], held, "2022-10", "2023-01") is False
    assert door_needed(["1"], held, "2022-10", "2023-02") is True
    assert door_needed(["1", "2"], held, "2023-01", "2025-01") is True
    with pytest.raises(HeldUnreadError, match=r"\['2'\] are published in no month before"):
        door_needed(["1", "2"], held, "2022-12", "2025-01")
    with pytest.raises(HeldUnreadError, match="no month from 2025-01 on"):
        door_needed(["1"], held, "2023-01", "2025-02")


def test_a_publication_goes_through_the_door_exactly_where_it_opens_what_is_held_unread(
    tree: Path, declaration: str
) -> None:
    held = ["2", "6"]

    assert door_for(["1"], held, "2022-10", "2023-01", None, tree=tree) is None
    opening = door_for(["2"], held, "2023-01", "2025-01", declaration, tree=tree)
    assert opening == opened(declaration, tree=tree)
    with pytest.raises(HeldUnreadError, match="--opened-by is given with what is held unread"):
        door_for(["2"], held, "2023-01", "2025-01", None, tree=tree)
    with pytest.raises(HeldUnreadError, match="--opened-by is given with what is held unread"):
        door_for(["1"], held, "2022-10", "2023-01", declaration, tree=tree)
    # A name that is no declaration's commit opens nothing.
    with pytest.raises(HeldUnreadError, match="names no commit"):
        door_for(["2"], held, "2023-01", "2025-01", "f" * 40, tree=tree)


def test_a_publication_adopts_scores_and_vocabulary_and_names_no_other_score(
    tmp_path: Path,
) -> None:
    adopted = ["durable/sha256/f1", "sha256:f1"]

    command = publication_command(
        "kelmarsh", ["2", "6"], tmp_path / "cut.txt", adopted, "6/2024-12"
    )

    assert command[1:5] == ["-m", "emblema.entrypoints.cli.publish_corpus", "--corpus", "kelmarsh"]
    assert command[5:9] == ["--subset", "2", "--subset", "6"]
    assert command[-8:-2] == ["--statistics-from", *adopted, "--vocabulary-from", *adopted]
    # No draw splits the months: one is named, since a few months leave a draw nothing to take.
    assert command[-2:] == ["--hold-out", "6/2024-12"]
    assert not {"--cleaning", "--normalisation", "--robust-bound", "--robust-floor"} & set(command)


def test_an_opening_is_made_by_the_door_alone() -> None:
    scripts = Path(__file__).resolve().parents[2] / "scripts"

    made = sorted(
        path.name
        for path in scripts.glob("*.py")
        if "Opening(" in path.read_text() and path.name != "fleet_held_out.py"
    )

    # A script that built one by hand would load what is held unread past every check.
    assert made == []


def test_a_clone_without_its_history_or_a_commit_without_a_parent_is_refused(
    tmp_path: Path, tree: Path, declaration: str
) -> None:
    root = git(tree, "rev-list", "--max-parents=0", "HEAD")
    shallow = tmp_path / "shallow"
    git(tmp_path, "clone", "-q", "--depth", "1", f"file://{tmp_path / 'origin.git'}", str(shallow))

    # A clone cut at the declaration cannot show that its parent held none.
    with pytest.raises(HeldUnreadError, match="shallow clone"):
        opened(declaration, tree=shallow)
    with pytest.raises(HeldUnreadError, match="has no parent"):
        opened(root, tree=tree)


def test_cells_of_opened_turbines_are_read_for_a_loss_once_the_reading_is_logged(
    tree: Path, declaration: str
) -> None:
    opening = opened(declaration, tree=tree)
    cells = tree / "data" / "cells"

    assert read_for_a_loss(tree / "data", tree=tree) is None
    mark(cells, opening)
    with pytest.raises(HeldUnreadError, match="the declared reading reads them first"):
        read_for_a_loss(cells, tree=tree)
    record(opening, {"purpose": "read"})
    assert read_for_a_loss(cells, tree=tree) == opening


def test_months_are_named_as_units_key_them_and_the_held_years_are_the_hours() -> None:
    from scripts import fleet_held_out, fleet_hours

    assert f"{fleet_hours.READ_UNTIL:%Y-%m}" == fleet_held_out.FIRST_HELD_MONTH
    assert f"{fleet_hours.HELD_UNTIL:%Y-%m}" == fleet_held_out.MONTH_AFTER_HELD
    with pytest.raises(HeldUnreadError, match="months are named YYYY-MM"):
        door_needed(["1"], ["2"], "2023-1", "2025-01")
