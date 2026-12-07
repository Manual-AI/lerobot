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

import json
from dataclasses import replace
from pathlib import Path

import pytest

pytest.importorskip("datasets", reason="datasets is required (install lerobot[dataset])")
pa = pytest.importorskip("pyarrow", reason="pyarrow is required (install lerobot[dataset])")
pq = pytest.importorskip("pyarrow.parquet", reason="pyarrow is required (install lerobot[dataset])")

from lerobot.datasets.subtask_timing import (  # noqa: E402
    SUBTASK_CATALOG_FILENAME,
    SUBTASK_INTERVALS_FILENAME,
    SUBTASK_TIMING_MANIFEST_PATH,
    SUBTASK_TIMING_TABLES_PATH,
    SubtaskCatalogEntry,
    SubtaskInterval,
    load_subtask_timing,
    write_subtask_timing,
)

pytestmark = pytest.mark.dataset

APPROACH = SubtaskCatalogEntry(3, "Approach", 1.0)
GRASP = SubtaskCatalogEntry(5, "Grasp", 2.5)
LIFT = SubtaskCatalogEntry(12, "Lift", 1.0)
CATALOG = [APPROACH, GRASP, LIFT]
INTERVALS = [
    SubtaskInterval(4, 0, 10, APPROACH.subtask_id),
    SubtaskInterval(4, 10, 20, GRASP.subtask_id),
    SubtaskInterval(4, 20, 30, LIFT.subtask_id),
    SubtaskInterval(4, 30, 33, GRASP.subtask_id),
    SubtaskInterval(9, 0, 1, APPROACH.subtask_id),
]
PROVENANCE = {"source": "annotation export", "annotation_revision": "source-1"}


def test_subtask_timing_round_trip(tmp_path):
    written = write_subtask_timing(tmp_path, reversed(CATALOG), reversed(INTERVALS), provenance=PROVENANCE)
    timing = load_subtask_timing(tmp_path, (4, 9))

    assert timing.catalog == tuple(CATALOG)
    assert timing.intervals == tuple(INTERVALS)
    assert timing.schedule(4, 33) == ((0, 10, 20, 30), (1.0, 2.5, 1.0, 2.5))
    assert timing.schedule(9, 1) == ((0,), (1.0,))
    assert timing.provenance == PROVENANCE
    assert timing.fingerprint() == written.fingerprint()
    assert timing.fingerprint() == load_subtask_timing(tmp_path, [9]).fingerprint()

    manifest = json.loads((tmp_path / SUBTASK_TIMING_MANIFEST_PATH).read_text())
    assert manifest == {"format_version": 1, "provenance": PROVENANCE, "fingerprint": timing.fingerprint()}
    tables = tmp_path / SUBTASK_TIMING_TABLES_PATH / timing.fingerprint()
    assert (tables / SUBTASK_CATALOG_FILENAME).is_file()
    assert (tables / SUBTASK_INTERVALS_FILENAME).is_file()


def test_subtask_timing_fingerprint_tracks_all_inputs(tmp_path):
    initial = write_subtask_timing(tmp_path, CATALOG, INTERVALS, provenance=PROVENANCE).fingerprint()
    reordered = write_subtask_timing(
        tmp_path, reversed(CATALOG), reversed(INTERVALS), provenance=dict(reversed(list(PROVENANCE.items())))
    )
    assert reordered.fingerprint() == initial

    edits = (
        ([APPROACH, replace(GRASP, stretch_factor=3.0), LIFT], INTERVALS, PROVENANCE),
        ([APPROACH, replace(GRASP, description="Close fingers"), LIFT], INTERVALS, PROVENANCE),
        (CATALOG, [replace(INTERVALS[0], subtask_id=LIFT.subtask_id), *INTERVALS[1:]], PROVENANCE),
        (CATALOG, [*INTERVALS[:-1], replace(INTERVALS[-1], end_frame=2)], PROVENANCE),
        (CATALOG, INTERVALS, {**PROVENANCE, "annotation_revision": "source-2"}),
    )
    fingerprints = {initial}
    for catalog, intervals, provenance in edits:
        updated = write_subtask_timing(tmp_path, catalog, intervals, provenance=provenance)
        assert load_subtask_timing(tmp_path).fingerprint() == updated.fingerprint()
        fingerprints.add(updated.fingerprint())
    assert len(fingerprints) == len(edits) + 1


@pytest.mark.parametrize("factor", [0, -1, float("nan"), float("inf"), True, "2.5"])
def test_subtask_timing_rejects_invalid_factors(tmp_path, factor):
    with pytest.raises(ValueError, match="stretch_factor for subtask_id 5 must be finite and positive"):
        write_subtask_timing(
            tmp_path, [replace(GRASP, stretch_factor=factor)], INTERVALS, provenance=PROVENANCE
        )


@pytest.mark.parametrize(
    ("catalog", "match"),
    [
        ([GRASP, GRASP], "Duplicate subtask_id 5"),
        ([replace(GRASP, subtask_id=-1)], "subtask_id must be a nonnegative int64"),
        ([replace(GRASP, subtask_id=5.0)], "subtask_id must be a nonnegative int64"),
        ([replace(GRASP, description=" ")], "Description for subtask_id 5"),
    ],
)
def test_subtask_timing_rejects_invalid_catalog_rows(tmp_path, catalog, match):
    with pytest.raises(ValueError, match=match):
        write_subtask_timing(tmp_path, catalog, INTERVALS, provenance=PROVENANCE)


@pytest.mark.parametrize(
    ("intervals", "match"),
    [
        ([SubtaskInterval(4, 0, 9, 999)], "Unknown subtask_id 999 in episode 4"),
        ([SubtaskInterval(4, 0, 0, 3)], "start_frame < end_frame"),
        ([SubtaskInterval(4, -1, 9, 3)], "start_frame must be a nonnegative int64"),
        ([SubtaskInterval(-1, 0, 9, 3)], "episode_index must be a nonnegative int64"),
        ([SubtaskInterval(4, 1, 9, 3)], "gap in episode 4"),
        ([SubtaskInterval(4, 0, 9, 3), SubtaskInterval(4, 10, 15, 5)], "gap in episode 4"),
        ([SubtaskInterval(4, 0, 9, 3), SubtaskInterval(4, 8, 15, 5)], "overlap in episode 4"),
    ],
)
def test_subtask_timing_rejects_invalid_intervals(tmp_path, intervals, match):
    with pytest.raises(ValueError, match=match):
        write_subtask_timing(tmp_path, CATALOG, intervals, provenance=PROVENANCE)


def test_subtask_timing_requires_presence_and_terminal_coverage(tmp_path):
    with pytest.raises(ValueError, match="requires a subtask timing manifest"):
        load_subtask_timing(tmp_path, [4])

    write_subtask_timing(tmp_path, CATALOG, INTERVALS, provenance=PROVENANCE)
    with pytest.raises(ValueError, match=r"Missing subtask timing intervals for selected episodes \[6\]"):
        load_subtask_timing(tmp_path, [4, 6])

    timing = load_subtask_timing(tmp_path, [4])
    for frame_count in (32, 34):
        with pytest.raises(
            ValueError, match=f"episode 4 end at frame 33, but the episode contains {frame_count}"
        ):
            timing.schedule(4, frame_count)


def test_subtask_timing_rejects_missing_or_unsupported_provenance(tmp_path):
    with pytest.raises(ValueError, match="nonempty JSON object"):
        write_subtask_timing(tmp_path, CATALOG, INTERVALS, provenance={})
    with pytest.raises(ValueError, match="finite JSON data"):
        write_subtask_timing(tmp_path, CATALOG, INTERVALS, provenance={"quality": float("nan")})
    with pytest.raises(ValueError, match="string object keys"):
        write_subtask_timing(tmp_path, CATALOG, INTERVALS, provenance={"counts": {1: 2}})

    write_subtask_timing(tmp_path, CATALOG, INTERVALS, provenance=PROVENANCE)
    path = tmp_path / SUBTASK_TIMING_MANIFEST_PATH
    manifest = json.loads(path.read_text())
    path.write_text(json.dumps({**manifest, "format_version": 2}))
    with pytest.raises(ValueError, match="Unsupported subtask timing format_version 2"):
        load_subtask_timing(tmp_path)
    del manifest["provenance"]
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="Missing subtask timing provenance"):
        load_subtask_timing(tmp_path)


def test_subtask_timing_rejects_changed_table_without_new_fingerprint(tmp_path):
    timing = write_subtask_timing(tmp_path, CATALOG, INTERVALS, provenance=PROVENANCE)
    path = tmp_path / SUBTASK_TIMING_TABLES_PATH / timing.fingerprint() / SUBTASK_CATALOG_FILENAME
    catalog = pq.read_table(path)
    # A writer must publish a new manifest when changing any timing data.
    catalog = catalog.set_column(2, "stretch_factor", pa.array([1.0, 3.0, 1.0]))
    pq.write_table(catalog, path)
    with pytest.raises(ValueError, match="fingerprint does not match"):
        load_subtask_timing(tmp_path)


def test_failed_rewrite_keeps_published_sidecars(tmp_path, monkeypatch):
    timing = write_subtask_timing(tmp_path, CATALOG, INTERVALS, provenance=PROVENANCE)
    replace_file = Path.replace

    def fail_intervals_replace(path, target):
        if target.name == SUBTASK_INTERVALS_FILENAME:
            raise OSError("unable to replace intervals")
        return replace_file(path, target)

    monkeypatch.setattr(Path, "replace", fail_intervals_replace)
    with pytest.raises(OSError, match="unable to replace intervals"):
        write_subtask_timing(
            tmp_path,
            [APPROACH, replace(GRASP, stretch_factor=3.0), LIFT],
            INTERVALS,
            provenance=PROVENANCE,
        )
    assert load_subtask_timing(tmp_path).fingerprint() == timing.fingerprint()
