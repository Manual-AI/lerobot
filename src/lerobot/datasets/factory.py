#!/usr/bin/env python

# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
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
import logging
import math
import random
from pprint import pformat
from typing import Literal, cast

import torch

from lerobot.configs import PreTrainedConfig
from lerobot.configs.default import ResolvedSplit
from lerobot.configs.online_action_resampling import OnlineActionResamplingMetadata
from lerobot.configs.rewards import RewardModelConfig
from lerobot.configs.train import TrainPipelineConfig
from lerobot.transforms import ImageTransforms
from lerobot.utils.constants import ACTION, IMAGENET_STATS, OBS_IMAGE, OBS_PREFIX, OBS_STATE, REWARD

from .dataset_metadata import LeRobotDatasetMetadata
from .lerobot_dataset import LeRobotDataset
from .multi_dataset import MultiLeRobotDataset
from .storage import DEFAULT_STORAGE_FORMAT, is_bucket_root, load_dataset_metadata
from .streaming_dataset import DEFAULT_STREAMING_SEED, StreamingLeRobotDataset
from .utils import resolve_episode_indices

logger = logging.getLogger(__name__)


def resolve_delta_timestamps(
    cfg: PreTrainedConfig | RewardModelConfig,
    ds_meta: LeRobotDatasetMetadata,
    rename_map: dict[str, str] | None = None,
) -> dict[str, list[float]] | None:
    """Resolves delta_timestamps by reading from the 'delta_indices' properties of the config.

    Args:
        cfg (PreTrainedConfig | RewardModelConfig): The config to read delta_indices from. Both
            ``PreTrainedConfig`` and concrete ``RewardModelConfig`` subclasses expose the
            ``{observation,action,reward}_delta_indices`` properties used below.
        ds_meta (LeRobotDatasetMetadata): The dataset from which features and fps are used to build
            delta_timestamps against.

    Returns:
        dict[str, list[float]] | None: A dictionary of delta_timestamps, e.g.:
            {
                "observation.state": [-0.04, -0.02, 0]
                "observation.action": [-0.02, 0, 0.02]
            }
            returns `None` if the resulting dict is empty.
    """
    # Only policies that opt into modality-specific history (currently Pi05 with MEM)
    # define these; everything else falls back to the shared observation indices.
    explicit_image_indices = getattr(cfg, "image_observation_delta_indices", None)
    image_indices = (
        explicit_image_indices if explicit_image_indices is not None else cfg.observation_delta_indices
    )
    explicit_state_indices = getattr(cfg, "state_observation_delta_indices", None)
    state_indices = (
        explicit_state_indices if explicit_state_indices is not None else cfg.observation_delta_indices
    )

    delta_timestamps: dict[str, list[float]] = {}
    matched_image_keys: list[str] = []
    for key in ds_meta.features:
        policy_key = (rename_map or {}).get(key, key)
        if policy_key == REWARD and cfg.reward_delta_indices is not None:
            delta_timestamps[key] = [i / ds_meta.fps for i in cfg.reward_delta_indices]
        if policy_key == ACTION and cfg.action_delta_indices is not None:
            delta_timestamps[key] = [i / ds_meta.fps for i in cfg.action_delta_indices]
        # `OBS_IMAGE` matches both the `observation.image` and `observation.images.<cam>`
        # conventions; matching `OBS_IMAGES` alone would silently give singular-key
        # datasets no image history at all.
        if policy_key.startswith(OBS_IMAGE):
            indices = image_indices
            matched_image_keys.append(key)
        elif policy_key == OBS_STATE:
            indices = state_indices
        else:
            indices = cfg.observation_delta_indices if policy_key.startswith(OBS_PREFIX) else None
        if indices is not None:
            delta_timestamps[key] = [i / ds_meta.fps for i in indices]

    # A policy asking for an image history that no dataset key can supply would train
    # on single frames without any error, so fail instead of degrading silently.
    if explicit_image_indices is not None and len(explicit_image_indices) > 1 and not matched_image_keys:
        raise ValueError(
            f"{type(cfg).__name__} requests {len(explicit_image_indices)} history frames per camera, but no "
            f"dataset feature maps to an image key. Dataset features: {sorted(ds_meta.features)}. "
            "Image keys must be named `observation.image*` after applying `--rename_map`."
        )

    if len(delta_timestamps) == 0:
        return None

    return delta_timestamps


def make_dataset(
    cfg: TrainPipelineConfig,
    *,
    online_action_metadata: OnlineActionResamplingMetadata | None = None,
) -> LeRobotDataset | StreamingLeRobotDataset:
    """Handles the logic of setting up delta timestamps and image transforms before creating a dataset.

    Args:
        cfg (TrainPipelineConfig): A TrainPipelineConfig config which contains a DatasetConfig and a PreTrainedConfig.

    Raises:
        NotImplementedError: The MultiLeRobotDataset is currently deactivated.

    Returns:
        LeRobotDataset | StreamingLeRobotDataset: a StreamingLeRobotDataset when `cfg.dataset.streaming` is set.
    """
    online = cfg.dataset.online_action_resampling
    if online is not None:
        policy = cfg.trainable_config
        if getattr(policy, "type", None) != "groot" or getattr(policy, "n_obs_steps", None) != 1:
            raise ValueError("online action resampling supports only single-observation GR00T")
        if getattr(policy, "action_delta_offset", 0) != 0 or not getattr(
            policy, "use_relative_actions", False
        ):
            raise ValueError(
                "online action resampling requires relative GR00T actions with action_delta_offset=0"
            )
        if not getattr(policy, "relative_eef_groups", None) or not getattr(
            policy, "relative_exclude_joints", None
        ):
            raise ValueError("online action resampling requires EEF-relative poses and absolute fingers")
        if cfg.dataset.streaming or cfg.rename_map:
            raise ValueError("online action resampling does not support streaming or feature renaming")

    # On the "gpu" backend the workers only decode; lerobot-train augments each batch on the policy device.
    image_transforms_cfg = cfg.dataset.image_transforms
    image_transforms = (
        ImageTransforms(image_transforms_cfg)
        if image_transforms_cfg.enable and image_transforms_cfg.backend == "dataloader"
        else None
    )

    if isinstance(cfg.dataset.repo_id, str):
        root, repo_type_name = cfg.dataset.root, cfg.dataset.repo_type
        if cfg.dataset.streaming and is_bucket_root(cfg.dataset.repo_id, root):
            # Streaming reads default-format buckets directly, so a bucket URI root selects
            # bucket mode instead of the object-store localization used by other formats.
            root, repo_type_name = None, "bucket"
        repo_type = cast(Literal["dataset", "bucket"], repo_type_name)
        # Storage-aware loader: same as LeRobotDatasetMetadata(...), plus support
        # for datasets whose root is an object-store URI (e.g. ``hf://``).
        ds_meta = load_dataset_metadata(
            cfg.dataset.repo_id,
            root=root,
            revision=cfg.dataset.revision,
            repo_type=repo_type,
        )
        delta_timestamps = resolve_delta_timestamps(cfg.trainable_config, ds_meta, cfg.rename_map)
        episodes = resolve_episode_indices(
            cfg.dataset.episodes, ds_meta.total_episodes, cfg.dataset.exclude_episodes
        )
        if cfg.dataset.streaming and ds_meta.storage_format != DEFAULT_STORAGE_FORMAT:
            raise ValueError(
                f"dataset.streaming=True is not supported for storage_format="
                f"{ds_meta.storage_format!r}: StreamingLeRobotDataset only reads the default "
                f"{DEFAULT_STORAGE_FORMAT!r} layout. Note that some formats (e.g. 'lance') "
                "support remote map-style access without streaming mode."
            )
        if not cfg.dataset.streaming:
            if repo_type == "bucket" and ds_meta.storage_format == DEFAULT_STORAGE_FORMAT:
                raise ValueError(
                    f"repo_type='bucket' is streaming-only for the default {DEFAULT_STORAGE_FORMAT!r} "
                    "storage format: set dataset.streaming=true to train from an HF Storage Bucket."
                )
            dataset = LeRobotDataset(
                cfg.dataset.repo_id,
                root=cfg.dataset.root,
                episodes=episodes,
                delta_timestamps=delta_timestamps,
                image_transforms=image_transforms,
                revision=cfg.dataset.revision,
                video_backend=cfg.dataset.video_backend,
                return_uint8=True,
                depth_output_unit=cfg.dataset.depth_output_unit,
                tolerance_s=cfg.tolerance_s,
                repo_type=repo_type,
                video_decoder_cache_size=cfg.dataset.video_decoder_cache_size,
                online_action_resampling=online,
                online_action_metadata=online_action_metadata,
            )
        else:
            dataset = StreamingLeRobotDataset(
                cfg.dataset.repo_id,
                root=root,
                episodes=episodes,
                delta_timestamps=delta_timestamps,
                image_transforms=image_transforms,
                revision=cfg.dataset.revision,
                seed=cfg.seed if cfg.seed is not None else DEFAULT_STREAMING_SEED,
                max_num_shards=max(1, cfg.num_workers),
                tolerance_s=cfg.tolerance_s,
                return_uint8=True,
                depth_output_unit=cfg.dataset.depth_output_unit,
                video_backend=cfg.dataset.video_backend,
                episode_pool_size=cfg.dataset.streaming_episode_pool_size,
                sampling_strategy=cfg.dataset.streaming_sampling_strategy,
                prefetch_episodes=cfg.dataset.streaming_prefetch_episodes,
                byte_budget_gb=cfg.dataset.streaming_byte_budget_gb,
                decode_threads=cfg.dataset.streaming_decode_threads,
                decoded_queue_size=cfg.dataset.streaming_decoded_queue_size,
                video_decoder_cache_size=cfg.dataset.video_decoder_cache_size,
                native_http_connections=cfg.dataset.streaming_native_http_connections,
                native_http_subranges=cfg.dataset.streaming_native_http_subranges,
                sidecar_lock_timeout_s=cfg.dataset.streaming_sidecar_lock_timeout_s,
                repeat=True,
                repo_type=repo_type,
            )
    else:
        raise NotImplementedError("The MultiLeRobotDataset isn't supported for now.")
        dataset = MultiLeRobotDataset(
            cfg.dataset.repo_id,
            # TODO(aliberts): add proper support for multi dataset
            # delta_timestamps=delta_timestamps,
            image_transforms=image_transforms,
            video_backend=cfg.dataset.video_backend,
        )
        logger.info(
            "Multiple datasets were provided. Applied the following index mapping to the provided datasets: "
            f"{pformat(dataset.repo_id_to_index, indent=2)}"
        )

    if cfg.dataset.use_imagenet_stats:
        for key in dataset.meta.camera_keys:
            if key in dataset.meta.depth_keys:
                continue  # Exclude depth keys from ImageNet stats
            dataset.meta.stats.setdefault(key, {})
            for stats_type, stats in IMAGENET_STATS.items():
                dataset.meta.stats[key][stats_type] = torch.tensor(stats, dtype=torch.float32)

    if online is not None:
        from lerobot.policies.groot.configuration_groot import GrootConfig
        from lerobot.policies.groot.processor_groot import _online_action_statistics_identity

        _online_action_statistics_identity(cast(GrootConfig, policy), dataset.meta)
        resolved = dataset.online_action_resampling
        if resolved is None:
            raise ValueError("online action resampling did not resolve against the dataset")
        saved = cfg.dataset.resolved_online_action_resampling
        if saved is not None and saved.fingerprint() != resolved.fingerprint():
            raise ValueError(
                "saved online action resampling differs from freshly resolved dataset provenance"
            )
        cfg.dataset.resolved_online_action_resampling = resolved
    elif cfg.dataset.resolved_online_action_resampling is not None:
        raise ValueError("saved online action resampling requires the same requested online mode")
    return dataset


def split_episodes_per_task(
    task_to_episodes: dict[str, list[int]], eval_split: float, mode: str, seed: int
) -> tuple[list[int], list[int]]:
    """Split each task's episodes into (train, eval), stratified per task."""
    rng = random.Random(seed)
    train_episodes: list[int] = []
    eval_episodes: list[int] = []
    for eps in task_to_episodes.values():
        # Always leave at least one training episode per task.
        n_eval = min(math.ceil(len(eps) * eval_split), len(eps) - 1)
        if n_eval <= 0:
            train_episodes.extend(eps)
        elif mode == "last":
            train_episodes.extend(eps[: len(eps) - n_eval])
            eval_episodes.extend(eps[len(eps) - n_eval :])
        else:
            held = set(rng.sample(range(len(eps)), n_eval))
            train_episodes.extend(e for i, e in enumerate(eps) if i not in held)
            eval_episodes.extend(e for i, e in enumerate(eps) if i in held)
    return train_episodes, eval_episodes


def make_train_eval_datasets(
    cfg: TrainPipelineConfig,
    *,
    online_action_metadata: OnlineActionResamplingMetadata | None = None,
) -> tuple[LeRobotDataset | StreamingLeRobotDataset, LeRobotDataset | None]:
    """Create train and optional eval datasets by splitting episodes based on eval_split.

    ceil(n_episodes * eval_split) episodes per task are held out for validation, either the last
    ones (`eval_split_mode="last"`) or a seeded random draw (`"random"`). Tasks with a single
    episode stay entirely in train. If eval_split == 0.0, or no task can spare an episode, returns
    (full_dataset, None). The resulting split is recorded in `cfg.dataset.resolved_split`.
    """
    full_dataset = make_dataset(cfg, online_action_metadata=online_action_metadata)

    # DatasetConfig.__post_init__ resolves an unset eval_split to a float; None only exists in the type.
    eval_split = cfg.dataset.eval_split
    if not eval_split:
        return full_dataset, None

    base_episodes = (
        full_dataset.episodes if full_dataset.episodes is not None else list(range(full_dataset.num_episodes))
    )

    episode_tasks = full_dataset.meta.episodes["tasks"]
    task_to_episodes: dict[str, list[int]] = {}
    for ep_idx in base_episodes:
        task_key = episode_tasks[ep_idx][0] if episode_tasks[ep_idx] else ""
        task_to_episodes.setdefault(task_key, []).append(ep_idx)

    seed = cfg.seed if cfg.seed is not None else 0
    train_episodes, eval_episodes = split_episodes_per_task(
        task_to_episodes, eval_split, cfg.dataset.eval_split_mode, seed
    )

    if not eval_episodes:
        logger.warning(
            f"eval_split={eval_split} holds out no episodes (every task has fewer than 2): "
            "training on all data without validation."
        )
        return full_dataset, None

    resolved = ResolvedSplit(
        mode=cfg.dataset.eval_split_mode,
        eval_split=eval_split,
        seed=seed,
        train_episodes=train_episodes,
        eval_episodes=eval_episodes,
    )
    saved = cfg.dataset.resolved_split
    if (
        cfg.resume
        and saved is not None
        and (saved.train_episodes != resolved.train_episodes or saved.eval_episodes != resolved.eval_episodes)
    ):
        changed = sorted(
            (set(saved.eval_episodes) ^ set(resolved.eval_episodes))
            | (set(saved.train_episodes) ^ set(resolved.train_episodes))
        )
        raise ValueError(
            "The train/eval episode split differs from the one saved in the checkpoint's "
            f"train_config.json (episodes that changed side or appeared/disappeared: {changed}). "
            "Resuming would train on previously held-out episodes."
        )
    cfg.dataset.resolved_split = resolved

    logger.info(
        f"Holding out {len(eval_episodes)} of {len(train_episodes) + len(eval_episodes)} episodes "
        f"({eval_split:.0%}, mode={cfg.dataset.eval_split_mode}, {len(task_to_episodes)} tasks) "
        "for validation; set --dataset.eval_split=0 to train on all data."
    )

    delta_timestamps = resolve_delta_timestamps(cfg.trainable_config, full_dataset.meta, cfg.rename_map)

    # On the "gpu" backend the workers only decode; lerobot-train augments each batch on the policy device.
    image_transforms_cfg = cfg.dataset.image_transforms
    train_image_transforms = (
        ImageTransforms(image_transforms_cfg)
        if image_transforms_cfg.enable and image_transforms_cfg.backend == "dataloader"
        else None
    )

    train_dataset = LeRobotDataset(
        cfg.dataset.repo_id,
        root=cfg.dataset.root,
        episodes=train_episodes,
        delta_timestamps=delta_timestamps,
        image_transforms=train_image_transforms,
        depth_output_unit=cfg.dataset.depth_output_unit,
        revision=cfg.dataset.revision,
        video_backend=cfg.dataset.video_backend,
        return_uint8=True,
        tolerance_s=cfg.tolerance_s,
        repo_type=cfg.dataset.repo_type,
        video_decoder_cache_size=cfg.dataset.video_decoder_cache_size,
        online_action_resampling=cfg.dataset.online_action_resampling,
        online_action_metadata=online_action_metadata,
    )

    eval_dataset = LeRobotDataset(
        cfg.dataset.repo_id,
        root=cfg.dataset.root,
        episodes=eval_episodes,
        delta_timestamps=delta_timestamps,
        image_transforms=None,
        depth_output_unit=cfg.dataset.depth_output_unit,
        revision=cfg.dataset.revision,
        video_backend=cfg.dataset.video_backend,
        return_uint8=True,
        tolerance_s=cfg.tolerance_s,
        repo_type=cfg.dataset.repo_type,
        video_decoder_cache_size=cfg.dataset.video_decoder_cache_size,
        online_action_resampling=cfg.dataset.online_action_resampling,
        online_action_metadata=online_action_metadata,
    )

    if cfg.dataset.use_imagenet_stats:
        for ds in (train_dataset, eval_dataset):
            for key in ds.meta.camera_keys:
                if key in ds.meta.depth_keys:
                    continue
                ds.meta.stats.setdefault(key, {})
                for stats_type, stats in IMAGENET_STATS.items():
                    ds.meta.stats[key][stats_type] = torch.tensor(stats, dtype=torch.float32)

    # Each dataset's metadata carries its resolved subset for statistics. The saved
    # config must retain the overall selection so the same split can be reloaded.
    return train_dataset, eval_dataset
