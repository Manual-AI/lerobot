"""Real dataset cadence and persisted final normalization integration checks."""

import json

import draccus
import numpy as np
import pytest
import torch

pytest.importorskip("datasets", reason="datasets is required (install lerobot[dataset])")

from lerobot.configs.default import DatasetConfig
from lerobot.configs.online_action_resampling import OnlineActionResamplingConfig
from lerobot.datasets.factory import make_dataset
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.groot.processor_groot import (
    GrootN17PackInputsStep,
    _infer_n1_7_action_groups,
    _make_relative_action_training_stats,
    _make_relative_action_training_stats_from_dataset_meta,
    make_groot_pre_post_processors_from_pretrained,
)
from tests.datasets.test_online_action_resampling import (
    NAMES,
    config,
    groot_config,
    raw_checkpoint,
    recording,
    training_config,
)

pytestmark = pytest.mark.dataset


@pytest.fixture(params=[(24, "right_ee"), (60, "right_ee"), (24, "right_wrist_cam"), (60, "right_wrist_cam")])
def cadence_dataset(tmp_path, request):
    fps, prefix = request.param
    names = [name.replace("right_ee", prefix) for name in NAMES]
    root = tmp_path / "dataset"
    features = {
        key: {"dtype": "float32", "shape": (len(names),), "names": names}
        for key in ("action", "observation.state")
    }
    dataset = LeRobotDataset.create("test/cadence", root=root, fps=fps, features=features, use_videos=False)
    for episode in range(3):
        states, actions = recording(55, shift=episode * 100)
        # Absolute finger populations distinguish selected from omitted episodes.
        states[:, -2:] += episode * 1000
        actions[:, -2:] += episode * 1000
        for state, action in zip(states[:, 1:], actions, strict=True):
            dataset.add_frame({"observation.state": state, "action": action, "task": "test"})
        dataset.save_episode()
    dataset.finalize()
    info_path = root / "meta" / "info.json"
    info = json.loads(info_path.read_text())
    audit = config()
    info["online_action_resampling"] = {
        "group_delays": {name.replace("right_ee", prefix): d for name, d in audit.group_delays.items()},
        "source_contract": audit.source_contract,
    }
    info_path.write_text(json.dumps(info))
    return root, fps


def selected_config(root, factor):
    cfg = training_config(root)
    cfg.dataset.episodes = [2]
    cfg.dataset.online_action_resampling = OnlineActionResamplingConfig(factor)
    cfg.trainable_config = groot_config()
    names = json.loads((root / "meta" / "info.json").read_text())["features"]["action"]["names"]
    cfg.trainable_config.relative_eef_groups = [names[0].removesuffix("_pos_x.pos")]
    return cfg


@pytest.mark.parametrize("factor", [1.0, 2.5, 10.0])
def test_real_cadence_scalar_batch_offline_and_statistics(cadence_dataset, factor):
    root, fps = cadence_dataset
    cfg = selected_config(root, factor)
    dataset = make_dataset(cfg)
    names = dataset.meta.features["action"]["names"]
    resolved = cfg.dataset.resolved_online_action_resampling
    assert resolved.source_fps == resolved.output_fps == fps
    assert resolved.selected_episodes == [2]
    assert dataset.delta_timestamps["action"] == [i / fps for i in range(30)]

    indices = [0, 20, 54]
    for index, batch in zip(indices, dataset.__getitems__(indices), strict=True):
        sample = dataset[index]
        offline, state, pad = dataset.get_online_action_sample(index)
        torch.testing.assert_close(batch["action"], sample["action"], rtol=0, atol=0)
        np.testing.assert_array_equal(offline, sample["action"])
        np.testing.assert_array_equal(state, sample["observation.state"])
        np.testing.assert_array_equal(pad, sample["action_is_pad"])
        query = index + (np.arange(30) + 2) / factor
        np.testing.assert_allclose(sample["action"][:, -1], 2000 + 5 * np.minimum(query, 56), atol=3e-4)
        np.testing.assert_array_equal(pad, query > 56)

    # Compare the complete native horizon, including statistics-only reconstruction.
    native = LeRobotDataset(
        "test/cadence",
        root=root,
        revision="a" * 40,
        episodes=[2],
        delta_timestamps={"action": [i / fps for i in range(40)]},
        online_action_resampling=OnlineActionResamplingConfig(factor),
        download_videos=False,
    )
    groups = _infer_n1_7_action_groups(
        names,
        action_dim=len(names),
        exclude_joints=["joint"],
        eef_groups=cfg.trainable_config.relative_eef_groups,
    )
    direct = _make_relative_action_training_stats(
        native, exclude_joints=["joint"], action_names=names, groups=groups
    )["action"]
    rebuilt = _make_relative_action_training_stats_from_dataset_meta(cfg.trainable_config, dataset.meta)[
        "action"
    ]
    for key in direct:
        np.testing.assert_array_equal(direct[key], rebuilt[key])
    count = min(55, int(np.floor(56 - 41 / factor)) + 1)
    expected = 2000 + 5 * (np.arange(count)[:, None] + (np.arange(40)[None] + 2) / factor)
    np.testing.assert_array_equal(rebuilt["count"], np.full(40, count))
    np.testing.assert_allclose(rebuilt["mean"][:, -1], expected.mean(axis=0), atol=3e-3, rtol=0)

    if factor == 1:
        cfg.dataset.online_action_resampling = None
        cfg.dataset.resolved_online_action_resampling = None
        ordinary = make_dataset(cfg)
        assert ordinary.online_action_resampling is None
        for index in indices:
            torch.testing.assert_close(ordinary[index]["action"], dataset[index]["action"], rtol=0, atol=0)
            torch.testing.assert_close(ordinary[index]["action_is_pad"], dataset[index]["action_is_pad"])


def test_json_replay_and_final_statistics_reload_bind_actual_facts(cadence_dataset, tmp_path):
    root, fps = cadence_dataset
    cfg = selected_config(root, 2.5)
    dataset = make_dataset(cfg)
    resolved = cfg.dataset.resolved_online_action_resampling
    saved_config = tmp_path / "dataset_config.json"
    saved_config.write_text(json.dumps(draccus.encode(cfg.dataset)))
    persisted = json.loads(saved_config.read_text())
    assert persisted["online_action_resampling"] == {"stretch_factor": 2.5, "use_subtask_timing": False}
    assert set(resolved.identity()) == {
        "stretch_factor",
        "source_revision",
        "source_fps",
        "output_fps",
        "action_delta_offset",
        "group_delays",
        "source_contract",
        "selected_episodes",
        "algorithm_version",
        "statistics_support",
        "delay_units",
    }
    assert persisted["resolved_online_action_resampling"]["source_fps"] == fps
    assert persisted["resolved_online_action_resampling"]["selected_episodes"] == [2]
    cfg.dataset = draccus.decode(DatasetConfig, persisted)
    dataset = make_dataset(cfg)

    policy = cfg.trainable_config
    raw = raw_checkpoint(tmp_path / "raw", baked_stats=True)
    pre, post = make_groot_pre_post_processors_from_pretrained(policy, str(raw), dataset_meta=dataset.meta)
    pack = next(step for step in pre.steps if isinstance(step, GrootN17PackInputsStep))
    expected = _make_relative_action_training_stats_from_dataset_meta(policy, dataset.meta)["action"]
    # Inspect final packed normalization, not an intermediate statistics dictionary.
    for key in ("min", "max", "mean", "std", "q01", "q99"):
        np.testing.assert_array_equal(
            np.asarray(pack.raw_stats["action"]["right_middle_joint"][key])[:, 0], expected[key][:, -1]
        )
    saved_processor = tmp_path / "processor"
    pre.save_pretrained(saved_processor)
    post.save_pretrained(saved_processor)
    reloaded, _ = make_groot_pre_post_processors_from_pretrained(
        policy, str(saved_processor), dataset_meta=dataset.meta
    )
    reloaded_pack = next(step for step in reloaded.steps if isinstance(step, GrootN17PackInputsStep))
    assert reloaded_pack.raw_stats == pack.raw_stats
    assert reloaded_pack.online_action_statistics_identity == pack.online_action_statistics_identity

    # Rebuild metadata through the real dataset factory for each independent drift.
    for field, value in (("episodes", [1]), ("online_action_resampling", OnlineActionResamplingConfig(10))):
        changed = selected_config(root, 2.5)
        setattr(changed.dataset, field, value)
        changed_dataset = make_dataset(changed)
        with pytest.raises(ValueError, match="statistics identity"):
            make_groot_pre_post_processors_from_pretrained(
                policy, str(saved_processor), dataset_meta=changed_dataset.meta
            )

    # A lineage hash can change without changing numerical actions: cached stats
    # still require the freshly audited source identity, not numerical coincidence.
    info_path = root / "meta" / "info.json"
    info = json.loads(info_path.read_text())
    info["online_action_resampling"]["source_contract"]["lineage"][0]["conversion_notes_sha256"] = "f" * 64
    info_path.write_text(json.dumps(info))
    changed_dataset = make_dataset(selected_config(root, 2.5))
    with pytest.raises(ValueError, match="statistics identity"):
        make_groot_pre_post_processors_from_pretrained(
            policy, str(saved_processor), dataset_meta=changed_dataset.meta
        )
    with pytest.raises(ValueError, match="freshly resolved"):
        make_dataset(cfg)


def test_subtask_timing_reaches_training_statistics_and_resume(cadence_dataset, tmp_path):
    from lerobot.datasets.subtask_timing import SubtaskCatalogEntry, SubtaskInterval, write_subtask_timing

    root, fps = cadence_dataset
    catalog = [
        SubtaskCatalogEntry(0, "approach", 1.0),
        SubtaskCatalogEntry(1, "grasp", 2.5),
        SubtaskCatalogEntry(2, "lift", 1.0),
    ]
    intervals = [
        SubtaskInterval(2, 0, 10, 0),
        SubtaskInterval(2, 10, 20, 1),
        SubtaskInterval(2, 20, 55, 2),
    ]
    write_subtask_timing(root, catalog, intervals, provenance={"source": "synthetic"})
    cfg = selected_config(root, 2.5)
    cfg.dataset.online_action_resampling = OnlineActionResamplingConfig(use_subtask_timing=True)
    # The CLI reaches dataset construction before policy feature inference.
    cfg.trainable_config.output_features = {}
    dataset = make_dataset(cfg)
    resolved = cfg.dataset.resolved_online_action_resampling
    assert resolved.stretch_factor is None
    assert resolved.source_fps == resolved.output_fps == fps
    assert resolved.selected_episodes == [2]
    assert resolved.use_subtask_timing

    sample = dataset[9]
    actions, state, pad = dataset.get_online_action_sample(9)
    np.testing.assert_array_equal(actions, sample["action"])
    np.testing.assert_array_equal(state, sample["observation.state"])
    np.testing.assert_array_equal(pad, sample["action_is_pad"])
    np.testing.assert_array_equal(dataset.__getitems__([9])[0]["action"], actions)
    # A two-frame hardware delay starting one frame before grasp reaches one
    # output frame into grasp, where each source frame takes 2.5 output frames.
    np.testing.assert_allclose(actions[0, -1], 2000 + 5 * 10.4, atol=2e-4)
    np.testing.assert_allclose(actions[24, -1], 2000 + 5 * 20, atol=2e-4)
    np.testing.assert_allclose(actions[25, -1], 2000 + 5 * 21, atol=2e-4)
    assert not pad.any()

    stats = _make_relative_action_training_stats_from_dataset_meta(cfg.trainable_config, dataset.meta)[
        "action"
    ]
    # Independent piecewise oracle for the absolute finger channel and valid
    # chunks. Both groups have equal usable output support after their delays.
    anchor = np.arange(55)
    warped_anchor = np.interp(anchor, [0, 10, 20, 55], [0, 10, 35, 70])
    valid = warped_anchor + 39 <= 69
    middle_ticks = warped_anchor[valid, None] + np.arange(40) + 2
    middle_source = np.interp(middle_ticks, [0, 10, 35, 72], [0, 10, 20, 57])
    np.testing.assert_array_equal(stats["count"], np.full(40, valid.sum()))
    np.testing.assert_allclose(stats["mean"][:, -1], (2000 + 5 * middle_source).mean(axis=0), atol=3e-3)

    cfg.dataset = draccus.decode(DatasetConfig, json.loads(json.dumps(draccus.encode(cfg.dataset))))
    assert make_dataset(cfg).online_action_resampling.fingerprint() == resolved.fingerprint()

    raw = raw_checkpoint(tmp_path / "raw-subtasks", baked_stats=True)
    policy = selected_config(root, 2.5).trainable_config
    pre, post = make_groot_pre_post_processors_from_pretrained(policy, str(raw), dataset_meta=dataset.meta)
    saved_processor = tmp_path / "processor-subtasks"
    pre.save_pretrained(saved_processor)
    post.save_pretrained(saved_processor)
    reloaded, _ = make_groot_pre_post_processors_from_pretrained(
        policy, str(saved_processor), dataset_meta=dataset.meta
    )
    pack = next(step for step in reloaded.steps if isinstance(step, GrootN17PackInputsStep))
    np.testing.assert_array_equal(
        np.asarray(pack.raw_stats["action"]["right_middle_joint"]["mean"])[:, 0], stats["mean"][:, -1]
    )

    catalog[1] = SubtaskCatalogEntry(1, "grasp", 3.0)
    write_subtask_timing(root, catalog, intervals, provenance={"source": "synthetic"})
    with pytest.raises(ValueError, match="freshly resolved"):
        make_dataset(cfg)
    cfg.dataset.resolved_online_action_resampling = None
    changed = make_dataset(cfg)
    with pytest.raises(ValueError, match="statistics identity"):
        make_groot_pre_post_processors_from_pretrained(
            policy, str(saved_processor), dataset_meta=changed.meta
        )


def test_subtask_and_scalar_request_are_mutually_exclusive():
    with pytest.raises(ValueError, match="mutually exclusive"):
        OnlineActionResamplingConfig(stretch_factor=1.0, use_subtask_timing=True).validate()
