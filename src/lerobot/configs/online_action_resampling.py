"""Serializable provenance and timing contract for online action targets."""

import hashlib
import json
import math
import re
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from typing import Any

ALGORITHM_VERSION = "state-tail-so3-output-delay-v1"
SUBTASK_ALGORITHM_VERSION = "state-tail-so3-subtask-output-delay-v1"


@dataclass
class OnlineActionResamplingConfig:
    """User request; timing, provenance and population come from the dataset."""

    stretch_factor: float | None = None
    use_subtask_timing: bool = False

    def validate(self) -> "OnlineActionResamplingConfig":
        if type(self.use_subtask_timing) is not bool:
            raise ValueError("online action resampling use_subtask_timing must be a boolean")
        if self.use_subtask_timing and self.stretch_factor is not None:
            raise ValueError("use_subtask_timing and stretch_factor are mutually exclusive")
        if self.stretch_factor is not None and (
            isinstance(self.stretch_factor, bool)
            or not math.isfinite(self.stretch_factor)
            or self.stretch_factor <= 0
        ):
            raise ValueError("online action resampling stretch_factor must be finite and positive")
        return self


@dataclass
class OnlineActionResamplingMetadata:
    """Audited source metadata supplied by a dataset or its provenance adapter.

    Delays must be explicit, including verified zero delays. The source contract
    carries the calibration and complete transformation lineage used by the audit.
    This is an adapter boundary, not a training configuration override.
    """

    group_delays: dict[str, int]
    source_contract: dict[str, Any]


@dataclass
class ResolvedOnlineActionResamplingConfig:
    stretch_factor: float | None = 1.0
    source_revision: str = ""
    source_fps: float = 30.0
    output_fps: float = 30.0
    action_delta_offset: int = 0
    group_delays: dict[str, int] = field(default_factory=dict)
    source_contract: dict[str, Any] = field(default_factory=dict)
    selected_episodes: list[int] | None = None
    algorithm_version: str = ALGORITHM_VERSION
    statistics_support: str = "exclude_whole_padded_chunk"
    use_subtask_timing: bool = False
    subtask_timing_sha256: str | None = None

    def validate(self) -> "ResolvedOnlineActionResamplingConfig":
        OnlineActionResamplingConfig(self.stretch_factor, self.use_subtask_timing).validate()
        if self.use_subtask_timing:
            if not isinstance(self.subtask_timing_sha256, str) or not re.fullmatch(
                r"[0-9a-f]{64}", self.subtask_timing_sha256
            ):
                raise ValueError("saved subtask timing requires a catalog and interval fingerprint")
        elif self.stretch_factor is None or self.subtask_timing_sha256 is not None:
            raise ValueError("saved scalar timing requires a stretch_factor and no subtask fingerprint")
        expected_algorithm = SUBTASK_ALGORITHM_VERSION if self.use_subtask_timing else ALGORITHM_VERSION
        if self.algorithm_version != expected_algorithm:
            raise ValueError("unsupported saved online action resampling algorithm_version")
        if self.statistics_support != "exclude_whole_padded_chunk":
            raise ValueError("unsupported saved online action resampling statistics_support")
        for name in ("source_fps", "output_fps"):
            value = getattr(self, name)
            if isinstance(value, bool) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"online action resampling {name} must be finite and positive")
        if not isinstance(self.source_revision, str) or not re.fullmatch(
            r"[0-9a-f]{40}", self.source_revision
        ):
            raise ValueError("online action resampling requires an immutable source_revision SHA")
        if self.action_delta_offset != 0:
            raise ValueError("online action resampling currently requires action_delta_offset=0")
        if (
            not isinstance(self.group_delays, dict)
            or not self.group_delays
            or any(type(v) is not int or v < 0 for v in self.group_delays.values())
        ):
            raise ValueError("group_delays must specify non-negative integer source-frame delays")
        if not isinstance(self.source_contract, dict):
            raise ValueError("source_contract requires explicit audited provenance")
        expected = {
            "reservoir": "state_plus_recorded_action_tail_v1",
            "recorded_action_semantics": "per_group_delay_compensated",
            "state_semantics": "pre_delay_same_frame",
            "rotation_encoding": "row_rot6d",
            "time_stretch_applied": False,
            "idm_applied": False,
        }
        for key, value in expected.items():
            actual = self.source_contract.get(key)
            if type(actual) is not type(value) or actual != value:
                raise ValueError(f"source_contract requires {key}={value!r}; missing pre-delay provenance")
        for key, size in (("calibration_sha256", 64),):
            if not re.fullmatch(rf"[0-9a-f]{{{size}}}", str(self.source_contract.get(key, ""))):
                raise ValueError(f"source_contract requires immutable {key}")
        lineage = self.source_contract.get("lineage")
        if not isinstance(lineage, list) or not lineage:
            raise ValueError("source_contract requires immutable lineage")
        seen = set()
        for index, stage in enumerate(lineage):
            if not isinstance(stage, dict):
                raise ValueError("source_contract lineage stages must be objects")
            revision = stage.get("revision")
            notes_hash = stage.get("conversion_notes_sha256")
            if (
                not isinstance(revision, str)
                or not re.fullmatch(r"[0-9a-f]{40}", revision)
                or revision in seen
            ):
                raise ValueError("source_contract lineage requires unique immutable revisions")
            if not isinstance(notes_hash, str) or not re.fullmatch(r"[0-9a-f]{64}", notes_hash):
                raise ValueError("source_contract lineage requires conversion_notes_sha256")
            seen.add(revision)
            next_revision = (
                lineage[index + 1].get("revision")
                if index + 1 < len(lineage) and isinstance(lineage[index + 1], dict)
                else None
            )
            if "parent_revision" not in stage or stage["parent_revision"] != next_revision:
                raise ValueError("source_contract lineage parent_revision must match the next stage")
        if lineage[0]["revision"] != self.source_revision:
            raise ValueError("source_contract lineage must start at the dataset source_revision")
        if self.source_contract.get("delay_stage_revision") not in seen:
            raise ValueError("source_contract delay_stage_revision must identify an audited lineage stage")
        historical_ref = self.source_contract.get("pre_delay_source_ref")
        if not isinstance(historical_ref, str) or not historical_ref:
            raise ValueError("source_contract requires the recorded pre_delay_source_ref")
        delay_revision = self.source_contract.get("delay_source_revision")
        if delay_revision is not None and not re.fullmatch(r"[0-9a-f]{40}", str(delay_revision)):
            raise ValueError("source_contract requires immutable delay_source_revision when supplied")
        pre_delay_revision = self.source_contract.get("pre_delay_source_revision")
        if pre_delay_revision is not None and not re.fullmatch(r"[0-9a-f]{40}", str(pre_delay_revision)):
            raise ValueError("source_contract requires immutable pre_delay_source_revision when supplied")
        if self.selected_episodes is not None:
            if not self.selected_episodes or any(type(v) is not int or v < 0 for v in self.selected_episodes):
                raise ValueError("selected_episodes must be a nonempty list of non-negative episode IDs")
            if len(set(self.selected_episodes)) != len(self.selected_episodes):
                raise ValueError("selected_episodes contains duplicate episode IDs")
        json.dumps(self.source_contract, allow_nan=False)
        return self

    def identity(self) -> dict[str, Any]:
        self.validate()
        value = asdict(self)
        for name in ("source_fps", "output_fps"):
            value[name] = float(value[name])
        if not self.use_subtask_timing:
            # Preserve the identity of existing scalar statistics and checkpoints.
            value["stretch_factor"] = float(value["stretch_factor"])
            del value["use_subtask_timing"]
            del value["subtask_timing_sha256"]
        value["delay_units"] = "source_frames_applied_in_output_time"
        if value["selected_episodes"] is not None:
            value["selected_episodes"] = sorted(value["selected_episodes"])
        return value

    def fingerprint(self) -> str:
        return hashlib.sha256(
            json.dumps(self.identity(), sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        ).hexdigest()


def resolve_online_action_resampling(
    requested: OnlineActionResamplingConfig,
    dataset_meta: Any,
    *,
    source_revision: str,
    selected_episodes: list[int] | None,
    metadata: OnlineActionResamplingMetadata | None = None,
) -> ResolvedOnlineActionResamplingConfig:
    """Resolve fresh dataset facts; callers compare saved replay values separately."""
    requested.validate()
    native = getattr(dataset_meta, "info", {}).get("online_action_resampling")
    if native is not None:
        if not isinstance(native, dict) or set(native) != {"group_delays", "source_contract"}:
            raise ValueError("invalid audited online action resampling metadata envelope")
        native_metadata = OnlineActionResamplingMetadata(**native)
        if metadata is not None and metadata != native_metadata:
            raise ValueError("provided online action metadata differs from native dataset provenance")
        metadata = native_metadata
    if metadata is None:
        raise ValueError(
            "online action resampling requires audited dataset provenance and explicit group delays"
        )
    population = (
        sorted(selected_episodes)
        if selected_episodes is not None
        else list(range(dataset_meta.total_episodes))
    )
    stretch_factor: float | None = requested.stretch_factor if requested.stretch_factor is not None else 1.0
    subtask_timing_sha256 = None
    if requested.use_subtask_timing:
        from lerobot.datasets.subtask_timing import load_subtask_timing

        subtask_timing_sha256 = load_subtask_timing(dataset_meta.root, population).fingerprint()
        stretch_factor = None
    return ResolvedOnlineActionResamplingConfig(
        stretch_factor=stretch_factor,
        source_revision=source_revision,
        source_fps=dataset_meta.fps,
        output_fps=dataset_meta.fps,
        group_delays=deepcopy(metadata.group_delays),
        source_contract=deepcopy(metadata.source_contract),
        selected_episodes=population,
        algorithm_version=SUBTASK_ALGORITHM_VERSION if requested.use_subtask_timing else ALGORITHM_VERSION,
        use_subtask_timing=requested.use_subtask_timing,
        subtask_timing_sha256=subtask_timing_sha256,
    ).validate()
