"""Fetch what a run reads from the artifact store before any process needs it.

Run from a notebook cell on a paid card or from the Mac: a block fetched once here is one a dozen
workers do not each fetch, and a transfer cut short continues from what it received.

    python scripts/fetch_published.py blocks WORKSPACE DIGEST [DIGEST ...]
    python scripts/fetch_published.py labels DIGEST
    python scripts/fetch_published.py archive DIGEST DIRECTORY
    python scripts/fetch_published.py holds DIGEST
    python scripts/fetch_published.py run DIGEST DIRECTORY

``labels`` unpacks the tasks' label archive where the tasks read it; ``archive`` unpacks any
transient archive ``put_archive.py`` wrote where it is named; ``holds`` says ``yes`` or ``no`` to
whether the store has such an archive. ``run`` unpacks the manifest a fine-tuning cell left of
its run — its ledger, logs and record — and beside it each product the record says is in the
store, so the directory reads as the run's fits and answers.
"""

import argparse
import io
import json
import tarfile
from collections.abc import Sequence
from pathlib import Path

from emblema.catalog.contracts.published_corpus_manifest_json import PublishedCorpusManifestJson
from emblema.config.settings import Settings
from emblema.entrypoints.configured import configured_store
from emblema.shared.adapters.windows.block_workspace import BlockWorkspace
from emblema.shared.kernel.artifacts import ArtifactRef
from emblema.shared.kernel.checksums import Checksum
from emblema.shared.ports.artifact_store import ArtifactStore
from emblema.shared.ports.exceptions import ArtifactNotFoundError

RAW = Path("data/raw")


def fetch_blocks(store: ArtifactStore, workspace: Path, digests: Sequence[str]) -> list[str]:
    """Each publication's block in the workspace; a line naming each."""
    blocks = BlockWorkspace(store, workspace)
    said = []
    for digest in digests:
        ref = ArtifactRef(f"durable/sha256/{digest}", Checksum.parse(f"sha256:{digest}"))
        manifest = PublishedCorpusManifestJson().decode(store.get(ref))
        path = blocks.fetched(manifest.block)
        said.append(f"{manifest.corpus}: {path.stat().st_size / 2**30:.1f} GB")
    return said


def fetch_archive(store: ArtifactStore, digest: str, destination: Path) -> int:
    """A transient archive unpacked at ``destination``; how many bytes it held."""
    data = store.get(transient(digest))
    destination.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(data)) as tar:
        tar.extractall(destination, filter="data")
    return len(data)


def transient(digest: str) -> ArtifactRef:
    return ArtifactRef(f"transient/sha256/{digest}", Checksum.parse(f"sha256:{digest}"))


def fetch_run(store: ArtifactStore, digest: str, destination: Path) -> list[str]:
    """A run's manifest and its products unpacked at ``destination``; a line naming each.

    Raises:
        SystemExit: If the store no longer holds a product the record says is there, once
            every other one is unpacked.
    """
    fetch_archive(store, digest, destination)
    if not (destination / "run.json").exists():
        # A cell that ended before its run began still hands over what it printed.
        return ["no run was recorded: cell.log says why"]
    record = json.loads((destination / "run.json").read_text())
    said, gone = [], []
    for piece in record["pieces"]:
        if piece["reference"] is None or piece["label"] in record["left"]:
            said.append(f"{piece['label']}: {piece['stands']}")
            continue
        try:
            held = fetch_archive(store, piece["reference"].rsplit(":", 1)[1], destination)
        except ArtifactNotFoundError:
            gone.append(piece["label"])
            continue
        said.append(f"{piece['label']}: {held} bytes")
    if gone:
        raise SystemExit(f"the store no longer holds {', '.join(gone)}")
    return said


def main(argv: Sequence[str] | None = None) -> None:  # pragma: no cover - environment
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    blocks = commands.add_parser("blocks")
    blocks.add_argument("workspace", type=Path)
    blocks.add_argument("digests", nargs="+")
    labels = commands.add_parser("labels")
    labels.add_argument("digest")
    archive = commands.add_parser("archive")
    archive.add_argument("digest")
    archive.add_argument("destination", type=Path)
    holds = commands.add_parser("holds")
    holds.add_argument("digest")
    run = commands.add_parser("run")
    run.add_argument("digest")
    run.add_argument("destination", type=Path)
    arguments = parser.parse_args(argv)
    store = configured_store(Settings())
    if arguments.command == "blocks":
        for line in fetch_blocks(store, arguments.workspace, arguments.digests):
            print(line, flush=True)
    elif arguments.command == "labels":
        print(f"labels: {fetch_archive(store, arguments.digest, RAW)} bytes", flush=True)
    elif arguments.command == "holds":
        print("yes" if store.exists(transient(arguments.digest)) else "no", flush=True)
    elif arguments.command == "run":
        for line in fetch_run(store, arguments.digest, arguments.destination):
            print(line, flush=True)
    else:
        held = fetch_archive(store, arguments.digest, arguments.destination)
        print(f"archive: {held} bytes", flush=True)


if __name__ == "__main__":  # pragma: no cover
    main()
