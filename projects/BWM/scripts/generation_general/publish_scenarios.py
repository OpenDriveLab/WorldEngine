"""Publish BWM staging artifacts using the SimEngine scenario-file contract."""
from __future__ import annotations

import argparse
import importlib.util
import os
import pickle
import sys
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, NamedTuple

CONFIG_LOADER_PATH = (
    Path(__file__).resolve().parent
    / "utils"
    / "config_loader.py"
)
CONFIG_LOADER_SPEC = importlib.util.spec_from_file_location(
    "bwm_publisher_config_loader",
    CONFIG_LOADER_PATH,
)
if CONFIG_LOADER_SPEC is None or CONFIG_LOADER_SPEC.loader is None:
    raise RuntimeError(f"Unable to load BWM config loader: {CONFIG_LOADER_PATH}")
CONFIG_LOADER = importlib.util.module_from_spec(CONFIG_LOADER_SPEC)
CONFIG_LOADER_SPEC.loader.exec_module(CONFIG_LOADER)
ConfigError = CONFIG_LOADER.ConfigError
load_entrypoint_config = CONFIG_LOADER.load_entrypoint_config


REQUIRED_SCENARIO_FIELDS = frozenset(
    {
        "id",
        "name",
        "token",
        "dataset",
        "map",
        "log_length",
        "sample_rate",
        "base_timestamp",
        "metadata",
        "cameras",
        "lidar",
        "object_track",
        "sdc_id",
        "map_features",
        "dynamic_map_states",
    }
)


class PublicationError(ValueError):
    """Raised when staging artifacts cannot be published safely."""


class PublicationResult(NamedTuple):
    """Summary of a completed publication."""

    destination: Path
    source_files: tuple[Path, ...]
    source_count: int
    scenario_count: int
    replaced: bool


def discover_source_files(output_dir: Path) -> list[Path]:
    """Return sorted immediate ``<source>/<source>.pkl`` artifacts."""
    staging_dir = Path(output_dir)
    if not staging_dir.is_dir():
        return []

    source_files = []
    for source_dir in staging_dir.iterdir():
        if not source_dir.is_dir():
            continue
        source_file = source_dir / f"{source_dir.name}.pkl"
        if source_file.is_file():
            source_files.append(source_file)
    return sorted(source_files)


def _load_source(source_path: Path) -> Mapping[str, Any]:
    try:
        with source_path.open("rb") as stream:
            payload = pickle.load(stream)
    except Exception as error:
        raise PublicationError(
            f"Unable to load source pickle {source_path}: {error}"
        ) from error

    if not isinstance(payload, Mapping):
        raise PublicationError(
            f"Source {source_path} must contain a mapping"
        )
    if not payload:
        raise PublicationError(f"Source {source_path} must not be empty")
    return payload


def _validate_scenario(
    scenario_id: object,
    scenario: object,
    source_path: Path,
) -> None:
    if not isinstance(scenario_id, str) or not scenario_id.strip():
        raise PublicationError(
            f"Source {source_path} contains a non-empty string scenario ID violation"
        )
    if not isinstance(scenario, Mapping):
        raise PublicationError(
            f"Source {source_path} scenario '{scenario_id}' must be a mapping"
        )

    missing_fields = sorted(REQUIRED_SCENARIO_FIELDS.difference(scenario))
    if missing_fields:
        raise PublicationError(
            f"Source {source_path} scenario '{scenario_id}' is missing "
            f"required fields: {', '.join(missing_fields)}"
        )

    for field in ("id", "name"):
        if scenario[field] != scenario_id:
            raise PublicationError(
                f"Source {source_path} scenario '{scenario_id}' has {field}="
                f"{scenario[field]!r}, which does not match the top-level key"
            )

    token = scenario["token"]
    if not isinstance(token, str) or not token.strip():
        raise PublicationError(
            f"Source {source_path} scenario '{scenario_id}' token must be "
            "a non-empty string"
        )


def merge_source_files(
    source_files: Sequence[Path],
) -> dict[str, Mapping[str, Any]]:
    """Validate and merge canonical source files without silent collisions."""
    if not source_files:
        raise PublicationError("No canonical BWM staging source files found")

    merged: dict[str, Mapping[str, Any]] = {}
    owners: dict[str, Path] = {}
    for source_path in sorted(Path(path) for path in source_files):
        payload = _load_source(source_path)
        for scenario_id in payload:
            if not isinstance(scenario_id, str) or not scenario_id.strip():
                _validate_scenario(scenario_id, payload[scenario_id], source_path)

        for scenario_id in sorted(payload):
            scenario = payload[scenario_id]
            _validate_scenario(scenario_id, scenario, source_path)
            if scenario_id in merged:
                raise PublicationError(
                    f"Duplicate scenario ID '{scenario_id}' in "
                    f"{owners[scenario_id]} and {source_path}"
                )
            merged[scenario_id] = scenario
            owners[scenario_id] = source_path

    return merged


def _validate_scenario_name(scenario_name: str) -> None:
    if (
        not isinstance(scenario_name, str)
        or not scenario_name.strip()
        or scenario_name in {".", ".."}
        or "/" in scenario_name
        or "\\" in scenario_name
    ):
        raise PublicationError(
            "scenario_name must be a non-empty safe path component"
        )


def publish_scenarios(
    output_dir: Path,
    publish_root: Path,
    scenario_name: str,
    overwrite: bool = False,
) -> PublicationResult:
    """Validate staging artifacts and atomically publish one canonical pickle."""
    _validate_scenario_name(scenario_name)
    source_files = tuple(discover_source_files(Path(output_dir)))
    merged = merge_source_files(source_files)

    destination = (
        Path(publish_root)
        / scenario_name
        / "all_scenarios.pkl"
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and not overwrite:
        raise PublicationError(
            f"Published scenario file already exists: {destination}; "
            "pass --overwrite to replace it"
        )

    replaced = destination.exists()
    temporary_path = None
    try:
        temporary_file = tempfile.NamedTemporaryFile(
            mode="wb",
            prefix=f".{destination.name}.",
            suffix=".tmp",
            dir=destination.parent,
            delete=False,
        )
        temporary_path = Path(temporary_file.name)
        with temporary_file as stream:
            pickle.dump(merged, stream, protocol=pickle.HIGHEST_PROTOCOL)
            stream.flush()
            os.fsync(stream.fileno())

        if overwrite:
            os.replace(temporary_path, destination)
        else:
            try:
                os.link(temporary_path, destination)
            except FileExistsError as error:
                raise PublicationError(
                    f"Published scenario file already exists: {destination}; "
                    "pass --overwrite to replace it"
                ) from error
            temporary_path.unlink()
        temporary_path = None
    except PublicationError:
        raise
    except Exception as error:
        raise PublicationError(
            f"Unable to publish scenario file {destination}: {error}"
        ) from error
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)

    return PublicationResult(
        destination=destination,
        source_files=source_files,
        source_count=len(source_files),
        scenario_count=len(merged),
        replaced=replaced,
    )


def parse_args(argv=None):
    """Parse the public BWM publication CLI."""
    parser = argparse.ArgumentParser(
        description="Publish BWM staging artifacts for SimEngine.",
    )
    parser.add_argument(
        "--config",
        required=True,
        help="Repository-relative path to a layered BWM scenario YAML.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Explicitly replace an existing all_scenarios.pkl.",
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    try:
        loaded = load_entrypoint_config(args.config)
        cfg = loaded.config
        for key in ("output_dir", "publish_root", "scenario_name"):
            if not cfg.get(key):
                raise PublicationError(
                    f"Layered BWM config must define {key}"
                )
        result = publish_scenarios(
            Path(cfg.output_dir),
            Path(cfg.publish_root),
            str(cfg.scenario_name),
            overwrite=args.overwrite,
        )
    except ConfigError as error:
        print(f"Configuration error: {error}", file=sys.stderr)
        return 2
    except PublicationError as error:
        print(f"Publication error: {error}", file=sys.stderr)
        return 2

    print(f"staging: {cfg.output_dir}")
    print(f"destination: {result.destination}")
    print(f"source_files: {result.source_count}")
    print(f"scenarios: {result.scenario_count}")
    print(f"replaced: {'yes' if result.replaced else 'no'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
