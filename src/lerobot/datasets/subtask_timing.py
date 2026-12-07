#!/usr/bin/env python

# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Versioned subtask timing metadata for annotation-driven action resampling."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field
from numbers import Integral, Real
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

SUBTASK_TIMING_FORMAT_VERSION = 1
SUBTASK_TIMING_MANIFEST_PATH = Path("meta/subtask_timing.json")
SUBTASK_TIMING_TABLES_PATH = Path("meta/subtask_timing")
SUBTASK_CATALOG_FILENAME = "subtasks.parquet"
SUBTASK_INTERVALS_FILENAME = "subtask_intervals.parquet"

_CATALOG_SCHEMA = pa.schema(
    [
        pa.field("subtask_id", pa.int64(), nullable=False),
        pa.field("description", pa.string(), nullable=False),
        pa.field("stretch_factor", pa.float64(), nullable=False),
    ]
)
_INTERVALS_SCHEMA = pa.schema(
    [
        pa.field("episode_index", pa.int64(), nullable=False),
        pa.field("start_frame", pa.int64(), nullable=False),
        pa.field("end_frame", pa.int64(), nullable=False),
        pa.field("subtask_id", pa.int64(), nullable=False),
    ]
)


@dataclass(frozen=True)
class SubtaskCatalogEntry:
    """Give a stable dataset-scoped subtask ID one description and stretch factor."""

    subtask_id: int
    description: str
    stretch_factor: float


@dataclass(frozen=True)
class SubtaskInterval:
    """Reference a catalog ID on an episode-local, half-open source frame interval."""

    episode_index: int
    start_frame: int
    end_frame: int
    subtask_id: int


@dataclass(frozen=True)
class SubtaskTiming:
    """A validated catalog and its sorted source-frame intervals."""

    catalog: tuple[SubtaskCatalogEntry, ...]
    intervals: tuple[SubtaskInterval, ...]
    _provenance_json: str = field(repr=False)
    _fingerprint: str = field(repr=False)
    _by_episode: dict[int, tuple[SubtaskInterval, ...]] = field(repr=False)
    _factors: dict[int, float] = field(repr=False)

    @property
    def provenance(self) -> dict[str, Any]:
        """Return the annotation provenance from the manifest."""
        return json.loads(self._provenance_json)

    def fingerprint(self) -> str:
        """Return the SHA-256 of the canonical version, provenance, catalog and intervals."""
        return self._fingerprint

    def schedule(self, episode_index: int, frame_count: int) -> tuple[tuple[int, ...], tuple[float, ...]]:
        """Check the episode's terminal boundary and return interval starts and factors."""
        episode_index = _frame_index(episode_index, "episode_index")
        frame_count = _frame_index(frame_count, "frame_count")
        episode = self._by_episode.get(episode_index)
        if episode is None:
            raise ValueError(f"Missing subtask timing intervals for episode {episode_index}.")
        if episode[-1].end_frame != frame_count:
            raise ValueError(
                f"Subtask timing intervals for episode {episode_index} end at frame {episode[-1].end_frame}, "
                f"but the episode contains {frame_count} frames."
            )
        return (
            tuple(interval.start_frame for interval in episode),
            tuple(self._factors[interval.subtask_id] for interval in episode),
        )


def _frame_index(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or not 0 <= value < 2**63:
        raise ValueError(f"{name} must be a nonnegative int64, got {value!r}.")
    return int(value)


def _canonical_json(value: Any) -> str:
    return json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":"))


def _unique_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"Duplicate JSON key {key!r}.")
        obj[key] = value
    return obj


def _validate_timing(
    catalog: Iterable[SubtaskCatalogEntry],
    intervals: Iterable[SubtaskInterval],
    provenance: Mapping[str, Any],
) -> SubtaskTiming:
    if not isinstance(provenance, Mapping) or not provenance:
        raise ValueError("Subtask timing provenance must be a nonempty JSON object.")
    try:
        provenance_json = _canonical_json(dict(provenance))
    except (TypeError, ValueError) as exc:
        raise ValueError("Subtask timing provenance must contain finite JSON data.") from exc
    normalized_provenance = json.loads(provenance_json)
    if normalized_provenance != provenance:
        raise ValueError("Subtask timing provenance must contain JSON data with string object keys.")

    by_id: dict[int, SubtaskCatalogEntry] = {}
    for entry in catalog:
        subtask_id = _frame_index(entry.subtask_id, "subtask_id")
        if subtask_id in by_id:
            raise ValueError(f"Duplicate subtask_id {subtask_id} in the subtask catalog.")
        if not isinstance(entry.description, str) or not entry.description.strip():
            raise ValueError(f"Description for subtask_id {subtask_id} must be a nonempty string.")
        factor = entry.stretch_factor
        if isinstance(factor, bool) or not isinstance(factor, Real):
            raise ValueError(f"stretch_factor for subtask_id {subtask_id} must be finite and positive.")
        try:
            factor = float(factor)
        except OverflowError:
            factor = math.inf
        if not math.isfinite(factor) or factor <= 0:
            raise ValueError(f"stretch_factor for subtask_id {subtask_id} must be finite and positive.")
        by_id[subtask_id] = SubtaskCatalogEntry(subtask_id, entry.description, factor)
    if not by_id:
        raise ValueError("Subtask timing catalog must contain at least one entry.")

    grouped: dict[int, list[SubtaskInterval]] = {}
    for interval in intervals:
        episode = _frame_index(interval.episode_index, "episode_index")
        start = _frame_index(interval.start_frame, "start_frame")
        end = _frame_index(interval.end_frame, "end_frame")
        subtask_id = _frame_index(interval.subtask_id, "subtask_id")
        if subtask_id not in by_id:
            raise ValueError(
                f"Unknown subtask_id {subtask_id} in episode {episode} interval [{start}, {end})."
            )
        if start >= end:
            raise ValueError(
                f"Episode {episode} interval [{start}, {end}) must satisfy start_frame < end_frame."
            )
        grouped.setdefault(episode, []).append(SubtaskInterval(episode, start, end, subtask_id))
    if not grouped:
        raise ValueError("Subtask timing must contain at least one episode interval.")

    by_episode: dict[int, tuple[SubtaskInterval, ...]] = {}
    for episode in sorted(grouped):
        ordered = tuple(sorted(grouped[episode], key=lambda interval: interval.start_frame))
        expected_start = 0
        for interval in ordered:
            if interval.start_frame != expected_start:
                problem = "gap" if interval.start_frame > expected_start else "overlap"
                raise ValueError(
                    f"Subtask timing {problem} in episode {episode}: expected an interval to start at "
                    f"frame {expected_start}, got {interval.start_frame}."
                )
            expected_start = interval.end_frame
        by_episode[episode] = ordered

    catalog_rows = tuple(by_id[subtask_id] for subtask_id in sorted(by_id))
    interval_rows = tuple(interval for episode in by_episode.values() for interval in episode)
    payload = {
        "format_version": SUBTASK_TIMING_FORMAT_VERSION,
        "provenance": normalized_provenance,
        "catalog": [asdict(entry) for entry in catalog_rows],
        "intervals": [asdict(interval) for interval in interval_rows],
    }
    fingerprint = hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()
    return SubtaskTiming(
        catalog_rows,
        interval_rows,
        provenance_json,
        fingerprint,
        by_episode,
        {entry.subtask_id: entry.stretch_factor for entry in catalog_rows},
    )


def _read_table(path: Path, schema: pa.Schema) -> list[dict[str, Any]]:
    try:
        table = pq.read_table(path)
    except (OSError, pa.ArrowException) as exc:
        raise ValueError(f"Could not read subtask timing table at {path}: {exc}") from exc
    if sorted(table.column_names) != sorted(schema.names) or any(
        table.schema.field(column.name).type != column.type for column in schema
    ):
        raise ValueError(f"Invalid subtask timing table schema at {path}. Expected {schema}.")
    return table.to_pylist()


def _read_manifest(root: Path) -> dict[str, Any]:
    path = Path(root) / SUBTASK_TIMING_MANIFEST_PATH
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_json_keys)
    except FileNotFoundError as exc:
        raise ValueError(
            f"Annotation-driven resampling requires a subtask timing manifest at {path}."
        ) from exc
    except (OSError, ValueError) as exc:
        raise ValueError(f"Could not read the subtask timing manifest at {path}: {exc}") from exc
    if not isinstance(manifest, dict):
        raise ValueError(f"Subtask timing manifest at {path} must be a JSON object.")
    version = manifest.get("format_version")
    if type(version) is not int or version != SUBTASK_TIMING_FORMAT_VERSION:
        raise ValueError(
            f"Unsupported subtask timing format_version {version!r} at {path}. "
            f"Expected {SUBTASK_TIMING_FORMAT_VERSION}."
        )
    fingerprint = manifest.get("fingerprint")
    if not isinstance(fingerprint, str) or not re.fullmatch(r"[0-9a-f]{64}", fingerprint):
        raise ValueError(f"Missing or invalid subtask timing fingerprint at {path}.")
    if "provenance" not in manifest:
        raise ValueError(f"Missing subtask timing provenance at {path}.")
    return manifest


def load_subtask_timing(root: Path, selected_episodes: Iterable[int] | None = None) -> SubtaskTiming:
    """Load dataset sidecars and require timing intervals for every selected episode.

    Call `schedule` with the actual source frame count when resolving each episode.
    """
    manifest = _read_manifest(root)
    tables = Path(root) / SUBTASK_TIMING_TABLES_PATH / manifest["fingerprint"]
    catalog = (
        SubtaskCatalogEntry(**row) for row in _read_table(tables / SUBTASK_CATALOG_FILENAME, _CATALOG_SCHEMA)
    )
    intervals = (
        SubtaskInterval(**row) for row in _read_table(tables / SUBTASK_INTERVALS_FILENAME, _INTERVALS_SCHEMA)
    )
    timing = _validate_timing(catalog, intervals, manifest["provenance"])
    if timing.fingerprint() != manifest["fingerprint"]:
        raise ValueError(
            f"Subtask timing fingerprint does not match the catalog, intervals and provenance at {root}."
        )
    if selected_episodes is not None:
        present = {interval.episode_index for interval in timing.intervals}
        missing = {_frame_index(episode, "episode_index") for episode in selected_episodes} - present
        if missing:
            raise ValueError(f"Missing subtask timing intervals for selected episodes {sorted(missing)}.")
    return timing


def write_subtask_timing(
    root: Path,
    catalog: Iterable[SubtaskCatalogEntry],
    intervals: Iterable[SubtaskInterval],
    *,
    provenance: Mapping[str, Any],
) -> SubtaskTiming:
    """Validate and write timing sidecars with an atomic manifest update.

    Intervals use original source frames. Use neutral entries with a factor of
    1.0 wherever the timeline needs explicit identity timing.
    """
    timing = _validate_timing(catalog, intervals, provenance)
    root = Path(root)
    manifest_path = root / SUBTASK_TIMING_MANIFEST_PATH
    tables = root / SUBTASK_TIMING_TABLES_PATH / timing.fingerprint()
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        "format_version": SUBTASK_TIMING_FORMAT_VERSION,
        "provenance": timing.provenance,
        "fingerprint": timing.fingerprint(),
    }
    with TemporaryDirectory(dir=manifest_path.parent) as temp_dir:
        staging = Path(temp_dir)
        catalog_table = pa.Table.from_pylist(
            [asdict(entry) for entry in timing.catalog], schema=_CATALOG_SCHEMA
        )
        intervals_table = pa.Table.from_pylist(
            [asdict(interval) for interval in timing.intervals], schema=_INTERVALS_SCHEMA
        )
        pq.write_table(catalog_table, staging / SUBTASK_CATALOG_FILENAME)
        pq.write_table(intervals_table, staging / SUBTASK_INTERVALS_FILENAME)
        tables.mkdir(parents=True, exist_ok=True)
        (staging / SUBTASK_CATALOG_FILENAME).replace(tables / SUBTASK_CATALOG_FILENAME)
        (staging / SUBTASK_INTERVALS_FILENAME).replace(tables / SUBTASK_INTERVALS_FILENAME)
        temporary_manifest = staging / manifest_path.name
        temporary_manifest.write_text(_canonical_json(manifest) + "\n", encoding="utf-8")
        temporary_manifest.replace(manifest_path)
    return timing
