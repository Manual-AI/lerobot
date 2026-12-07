"""Time-stretched action targets with recorded observations and anchor sampling.

The supported reservoir is a pre-delay state trace plus retained compensated action
samples at its tail. Every episode's overlap is checked exactly before use. Queries
are obtained by adding group delay in output time, then mapping to source frames
using the scalar factor or the cumulative subtask schedule. This module is also
the video-free offline/statistics API.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from lerobot.configs.online_action_resampling import (
    OnlineActionResamplingConfig,
    ResolvedOnlineActionResamplingConfig,
)
from lerobot.utils.import_utils import _scipy_available, require_package

__all__ = [
    "OnlineActionResamplingConfig",
    "ResolvedOnlineActionResamplingConfig",
    "ActionTargetTiming",
    "EpisodeActionResampler",
    "DatasetActionResampler",
    "build_absolute_action_targets",
]

if TYPE_CHECKING or _scipy_available:
    from scipy.spatial.transform import Rotation

_SubtaskSchedule = tuple[Sequence[int], Sequence[float]]


@dataclass(frozen=True)
class ActionTargetTiming:
    """One group's action columns, output-time delay, and sampled source positions.

    `source_frames` contains the possibly fractional, clipped frame positions in
    the episode reservoir. `is_pad` marks queries beyond that group's support.
    Both arrays have shape (B, T).
    """

    action_indices: tuple[int, ...]
    delay_seconds: float
    source_frames: np.ndarray
    is_pad: np.ndarray


def _resolve_groups(
    action_names: list[str], state_names: list[str], config: ResolvedOnlineActionResamplingConfig
) -> list[tuple[str, int, list[int], list[int], bool]]:
    if len(set(action_names)) != len(action_names) or len(set(state_names)) != len(state_names):
        raise ValueError("online action resampling requires unique action/state feature names")
    if not set(action_names).issubset(state_names):
        raise ValueError("every action channel must have a same-named pre-delay state channel")
    used: set[str] = set()
    groups = []
    for name, delay in config.group_delays.items():
        if name.endswith(("_ee_pose", "_wrist_cam_pose")):
            prefix = name.removesuffix("_pose")
            names = [f"{prefix}_pos_{axis}.pos" for axis in "xyz"] + [
                f"{prefix}_rot_{i}.pos" for i in range(6)
            ]
            if not set(names).issubset(action_names):
                raise ValueError(f"pose group {name!r} requires named xyz and six row-rotation channels")
            rotation = True
        else:
            names = [name]
            if name not in action_names or any(
                component in name
                for component in ("_ee_rot_", "_ee_pos_", "_wrist_cam_rot_", "_wrist_cam_pos_")
            ):
                raise ValueError(f"unsupported group {name!r}; pose components must share one group delay")
            rotation = False
        if used.intersection(names):
            raise ValueError("action resampling groups overlap")
        used.update(names)
        groups.append(
            (
                name,
                delay,
                [action_names.index(n) for n in names],
                [state_names.index(n) for n in names],
                rotation,
            )
        )
    if used != set(action_names):
        raise ValueError(
            f"group_delays must cover every action channel; missing {sorted(set(action_names) - used)}"
        )
    return groups


def _rotation_matrices(values: np.ndarray) -> np.ndarray:
    rows: NDArray[np.float64] = values.reshape(-1, 2, 3).astype(np.float64)
    first = rows[:, 0]
    norm = np.linalg.norm(first, axis=-1, keepdims=True)
    if np.any(norm < 1e-8):
        raise ValueError("degenerate row_rot6d first row")
    first = first / norm
    second = rows[:, 1] - np.sum(first * rows[:, 1], axis=-1, keepdims=True) * first
    norm = np.linalg.norm(second, axis=-1, keepdims=True)
    if np.any(norm < 1e-8):
        raise ValueError("degenerate row_rot6d second row")
    second = second / norm
    return np.stack((first, second, np.cross(first, second)), axis=1)


class _SubtaskTimeWarp:
    """Continuous piecewise-linear map in source-frame-equivalent output units."""

    def __init__(self, source_starts: np.ndarray, factors: np.ndarray, last_source: int):
        self.source_starts = source_starts
        self.factors = factors
        # Each factor scales the interval from its start to the following start.
        # The last factor also covers the retained delay tail for each group.
        with np.errstate(over="ignore"):
            durations = np.diff(source_starts) * factors[:-1]
            self.output_starts = np.concatenate(([0.0], np.cumsum(durations)))
            self.time_to_last_start = np.concatenate((np.cumsum(durations[::-1])[::-1], [0.0]))
            last_output = self.output_time(last_source)
            endpoint_spacing = np.spacing(np.append(self.output_starts[1:], last_output))
        active = np.diff(source_starts, append=last_source) > 0
        if (
            not np.isfinite(last_output)
            or not np.all(self.output_starts[1:] > self.output_starts[:-1])
            or np.any(factors[active] < endpoint_spacing[active])
        ):
            raise ValueError("subtask timing schedule requires distinct, finite float64 output times")

    def output_time(self, source_frame: int | np.ndarray) -> np.float64 | np.ndarray:
        interval = np.searchsorted(self.source_starts, source_frame, side="right") - 1
        return (
            self.output_starts[interval]
            + (source_frame - self.source_starts[interval]) * self.factors[interval]
        )

    def _elapsed(
        self,
        anchors: np.ndarray,
        anchor_interval: np.ndarray,
        endpoints: int | np.ndarray,
        endpoint_interval: int | np.ndarray,
    ) -> np.ndarray:
        next_interval = np.minimum(anchor_interval + 1, endpoint_interval)
        # Take the difference between the smaller cumulative times to retain
        # precision when there are many warped frames outside the requested span.
        prefix = self.output_starts[endpoint_interval]
        suffix = self.time_to_last_start[next_interval]
        between = np.where(
            prefix < suffix,
            prefix - self.output_starts[next_interval],
            suffix - self.time_to_last_start[endpoint_interval],
        )
        return np.where(
            anchor_interval == endpoint_interval,
            (endpoints - anchors) * self.factors[anchor_interval],
            (self.source_starts[next_interval] - anchors) * self.factors[anchor_interval]
            + between
            + (endpoints - self.source_starts[endpoint_interval]) * self.factors[endpoint_interval],
        )

    def source_queries(
        self, anchors: np.ndarray, offsets: np.ndarray, last_source: int
    ) -> tuple[np.ndarray, np.ndarray]:
        anchor_interval = np.asarray(np.searchsorted(self.source_starts, anchors, side="right")) - 1
        # Compare the requested offset with the span from the anchor. Adding
        # absolute output times can round an exact terminal query past support.
        remaining = self._elapsed(anchors, anchor_interval, last_source, len(self.source_starts) - 1)
        is_pad = offsets > remaining
        valid_offsets = np.minimum(offsets, remaining)
        bounded = np.minimum(self.output_time(anchors) + valid_offsets, self.output_time(last_source))
        interval = np.searchsorted(self.output_starts, bounded, side="right") - 1
        query = (
            self.source_starts[interval] + (bounded - self.output_starts[interval]) / self.factors[interval]
        )
        # Preserve recorded samples, including their rotation encoding, when a
        # query exactly equals their mapped span from the anchor.
        nearest = np.clip(np.rint(query), anchors, last_source)
        nearest_interval = np.asarray(np.searchsorted(self.source_starts, nearest, side="right")) - 1
        exact = self._elapsed(anchors, anchor_interval, nearest, nearest_interval) == valid_offsets
        query = np.where(exact, nearest, query)
        return np.where(offsets >= remaining, last_source, query), is_pad


class EpisodeActionResampler:
    """Validated numeric episode, reusable across arbitrary anchors and horizons."""

    def __init__(
        self,
        states: np.ndarray,
        actions: np.ndarray,
        action_names: list[str],
        state_names: list[str],
        config: ResolvedOnlineActionResamplingConfig,
        *,
        subtask_schedule: _SubtaskSchedule | None = None,
    ):
        self.config = config.validate()
        self.states = np.asarray(states)
        self.actions = np.asarray(actions)
        if (
            self.states.ndim != 2
            or self.actions.ndim != 2
            or len(self.states) != len(self.actions)
            or not len(self.actions)
        ):
            raise ValueError("states/actions must be nonempty aligned episode matrices")
        if self.states.shape[1] != len(state_names) or self.actions.shape[1] != len(action_names):
            raise ValueError("state/action names must match their feature dimensions")
        groups = _resolve_groups(action_names, state_names, config)
        if config.use_subtask_timing != (subtask_schedule is not None):
            raise ValueError("subtask timing mode and the numeric episode's subtask schedule must agree")
        self._stretch_factor = config.stretch_factor
        self._time_warp: _SubtaskTimeWarp | None = None
        if subtask_schedule is not None:
            starts = np.asarray(subtask_schedule[0])
            factors = np.asarray(subtask_schedule[1], dtype=np.float64)
            if (
                starts.ndim != 1
                or not len(starts)
                or not np.issubdtype(starts.dtype, np.integer)
                or starts[0] != 0
                or np.any(starts[1:] <= starts[:-1])
                or starts[-1] >= len(self.actions)
                or factors.shape != starts.shape
                or not np.isfinite(factors).all()
                or np.any(factors <= 0)
            ):
                raise ValueError("invalid subtask timing schedule for numeric episode")
            if np.all(factors == factors[0]):
                self._stretch_factor = float(factors[0])
            else:
                last_source = len(self.actions) - 1 + max(config.group_delays.values())
                self._time_warp = _SubtaskTimeWarp(starts, factors, last_source)
        state_channels = [state_names.index(name) for name in action_names]
        if not np.isfinite(self.states[:, state_channels]).all() or not np.isfinite(self.actions).all():
            raise ValueError("state/action reservoir contains non-finite values")
        self._group_names = tuple(name for name, *_ in groups)
        self.groups = []
        for name, delay, ai, si, rotation in groups:
            if delay >= len(self.actions):
                raise ValueError(f"episode too short to verify pre-delay overlap for {name}")
            if not np.array_equal(self.actions[: len(self.actions) - delay, ai], self.states[delay:, si]):
                raise ValueError(f"pre-delay state/action overlap mismatch for {name}")
            reservoir = (
                np.concatenate((self.states[:, si], self.actions[-delay:, ai]), axis=0)
                if delay
                else self.states[:, si].copy()
            )
            rotations, rotvecs = None, None
            if rotation:
                require_package("scipy", extra="scipy-dep")
                rotations = Rotation.from_matrix(_rotation_matrices(reservoir[:, 3:]))
                rotvecs = (rotations[:-1].inv() * rotations[1:]).as_rotvec()
            self.groups.append((delay, ai, reservoir, rotations, rotvecs))

    def targets(
        self, anchor_indices: list[int] | np.ndarray, chunk_size: int
    ) -> tuple[np.ndarray, np.ndarray]:
        return self._sample_targets(anchor_indices, chunk_size)

    def targets_with_timing(
        self, anchor_indices: list[int] | np.ndarray, chunk_size: int
    ) -> tuple[np.ndarray, np.ndarray, dict[str, ActionTargetTiming]]:
        """Return targets and their aggregate padding, with timing keyed by action group name."""
        timing: dict[str, ActionTargetTiming] = {}
        targets, is_pad = self._sample_targets(anchor_indices, chunk_size, timing)
        return targets, is_pad, timing

    def _sample_targets(
        self,
        anchor_indices: list[int] | np.ndarray,
        chunk_size: int,
        timing: dict[str, ActionTargetTiming] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        anchors = np.asarray(anchor_indices)
        if (
            anchors.ndim != 1
            or not np.issubdtype(anchors.dtype, np.integer)
            or np.any(anchors < 0)
            or np.any(anchors >= len(self.actions))
        ):
            raise ValueError("anchor_indices must be episode-local integer row indices")
        if type(chunk_size) is not int or chunk_size <= 0:
            raise ValueError("chunk_size must be a positive integer")
        shape = (len(anchors), chunk_size)
        targets = np.empty((*shape, self.actions.shape[1]), dtype=self.actions.dtype)
        is_pad: NDArray[np.bool_] = np.zeros(shape, dtype=bool)
        cfg = self.config
        warp = self._time_warp
        steps: np.ndarray = np.arange(chunk_size, dtype=np.float64 if warp is not None else None)
        offsets = steps[None, :] * cfg.source_fps / cfg.output_fps
        for group_idx, (delay, ai, reservoir, rotations, rotvecs) in enumerate(self.groups):
            # Delay d/fs seconds remains fixed in robot/output time as s changes.
            last_source = len(reservoir) - 1
            if warp is None:
                assert self._stretch_factor is not None
                query = anchors[:, None] + (offsets + delay) / self._stretch_factor
                group_pad = (query < 0) | (query > last_source)
            else:
                query, group_pad = warp.source_queries(anchors[:, None], offsets + delay, last_source)
            is_pad |= group_pad
            query = np.clip(query, 0, last_source)
            if timing is not None:
                timing[self._group_names[group_idx]] = ActionTargetTiming(
                    action_indices=tuple(ai),
                    delay_seconds=delay / cfg.source_fps,
                    source_frames=query,
                    is_pad=group_pad,
                )
            lower = np.floor(query).astype(np.int64)
            upper = np.ceil(query).astype(np.int64)
            fraction = query - lower
            values = reservoir[lower].copy()
            fractional = fraction != 0
            if np.any(fractional):
                alpha = fraction[fractional, None]
                values[fractional] = (1 - alpha) * reservoir[lower[fractional]] + alpha * reservoir[
                    upper[fractional]
                ]
                if rotations is not None:
                    assert rotvecs is not None
                    idx = lower[fractional]
                    interpolated = rotations[idx] * Rotation.from_rotvec(rotvecs[idx] * alpha)
                    values[fractional, 3:] = interpolated.as_matrix()[:, :2].reshape(-1, 6)
            # Exact integer samples never take a rotation round trip.
            targets[..., ai] = values
        return targets, is_pad


def build_absolute_action_targets(
    states: np.ndarray,
    actions: np.ndarray,
    action_names: list[str],
    state_names: list[str],
    anchor_indices: list[int] | np.ndarray,
    chunk_size: int,
    config: ResolvedOnlineActionResamplingConfig,
    *,
    subtask_schedule: _SubtaskSchedule | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (B,T,D) absolute targets and (B,T) padding, without videos or torch.

    Annotation timing takes the episode's interval starts and stretch factors as
    `subtask_schedule`, as returned by `SubtaskTiming.schedule`.
    """
    return EpisodeActionResampler(
        states, actions, action_names, state_names, config, subtask_schedule=subtask_schedule
    ).targets(anchor_indices, chunk_size)


class DatasetActionResampler:
    """Video-free numeric index for the selected map-style episodes.

    Construction validates *every* loaded episode, not only episodes sampled for
    previews or statistics. Arrays are small compared with video and can be copied
    safely to DataLoader workers. No action chunk cache changes the anchor sampler.
    """

    def __init__(self, dataset, config: ResolvedOnlineActionResamplingConfig):
        config.validate()
        if dataset.meta.storage_format != "lerobot":
            raise ValueError("online action resampling currently requires the default parquet dataset")
        if dataset.revision != config.source_revision:
            raise ValueError("dataset revision does not match online action resampling source_revision")
        if dataset.meta.fps != config.source_fps:
            raise ValueError("dataset FPS does not match online action resampling source_fps")
        stamps = (dataset.delta_timestamps or {}).get("action")
        if not stamps or not np.allclose(
            stamps, np.arange(len(stamps)) / dataset.meta.fps, rtol=0, atol=1e-9
        ):
            raise ValueError(
                "online action resampling requires a contiguous action horizon starting at offset zero"
            )
        for key, values in (dataset.delta_timestamps or {}).items():
            if key != "action" and values != [0.0]:
                raise ValueError("online action resampling only supports a single current observation")
        self.chunk_size = len(stamps)
        reader = dataset._ensure_reader()
        if not hasattr(reader, "hf_dataset"):
            raise ValueError("online action resampling requires the default parquet reader")
        if reader.hf_dataset is None:
            reader.load_and_activate()
        numeric = reader.hf_dataset.select_columns(
            ["action", "observation.state", "episode_index", "frame_index"]
        ).with_format("numpy")[:]
        states = np.asarray(numeric["observation.state"])
        actions = np.asarray(numeric["action"])
        self.episode_indices = np.asarray(numeric["episode_index"]).reshape(-1)
        self.frame_indices = np.asarray(numeric["frame_index"]).reshape(-1)
        selected = sorted(int(v) for v in np.unique(self.episode_indices))
        if selected != config.selected_episodes:
            raise ValueError("loaded episodes differ from the resolved online action resampling selection")
        timing = None
        if config.use_subtask_timing:
            from .subtask_timing import load_subtask_timing

            timing = load_subtask_timing(dataset.meta.root, selected)
            if timing.fingerprint() != config.subtask_timing_sha256:
                raise ValueError(
                    "subtask timing fingerprint differs from the resolved online action resampling"
                )
        self.config = config
        features = dataset.meta.features
        action_names = features["action"].get("names")
        state_names = features["observation.state"].get("names")
        if not isinstance(action_names, list) or not isinstance(state_names, list):
            raise ValueError("online action resampling requires named action and state feature schemas")
        self.episodes = {}
        for episode in selected:
            rows = np.flatnonzero(self.episode_indices == episode)
            if not np.array_equal(self.frame_indices[rows], np.arange(len(rows))):
                raise ValueError(f"episode {episode} must contain every contiguous source frame")
            try:
                self.episodes[episode] = EpisodeActionResampler(
                    states[rows],
                    actions[rows],
                    action_names,
                    state_names,
                    self.config,
                    subtask_schedule=timing.schedule(episode, len(rows)) if timing is not None else None,
                )
            except ValueError as exc:
                raise ValueError(f"online action resampling episode {episode}: {exc}") from exc

    def sample(self, index: int, chunk_size: int | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        episode = self.episodes[int(self.episode_indices[index])]
        anchor = int(self.frame_indices[index])
        action, pad = episode.targets([anchor], self.chunk_size if chunk_size is None else chunk_size)
        return action[0], episode.states[anchor], pad[0]

    def apply(self, items: list[dict], indices: list[int]) -> list[dict]:
        import torch

        # Grouping lets batched data loading share SO(3) operations per episode.
        positions: dict[int, list[int]] = {}
        for pos, index in enumerate(indices):
            positions.setdefault(int(self.episode_indices[index]), []).append(pos)
        for episode_id, batch_positions in positions.items():
            anchors = [int(self.frame_indices[indices[pos]]) for pos in batch_positions]
            actions, pads = self.episodes[episode_id].targets(anchors, self.chunk_size)
            for row, pos in enumerate(batch_positions):
                items[pos]["action"] = torch.from_numpy(actions[row])
                items[pos]["action_is_pad"] = torch.from_numpy(pads[row])
        return items
