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

"""Deployment warmup inputs must be valid for checkpoints whose state is not zero-valid."""

from dataclasses import dataclass, field
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from lerobot.configs.types import FeatureType, NormalizationMode, PolicyFeature
from lerobot.inference import FeatureSpec, ObservationSnapshot
from lerobot.lerobot_types import TransitionKey
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.processor_act import make_act_pre_post_processors
from lerobot.policies.groot.processor_groot import GrootN17PackInputsStep
from lerobot.policies.groot.utils import relative_eef_to_absolute
from lerobot.processor import PolicyProcessorPipeline, ProcessorStep
from lerobot.remote_inference import deployment as serving
from lerobot.remote_inference.configs import ExecutionConfig, ModelConfig, ServerConfig
from lerobot.remote_inference.deployment import load_deployment, warmup_observation
from lerobot.transport.zenoh import ZenohConfig
from lerobot.utils.constants import ACTION, OBS_ENV_STATE, OBS_STATE
from tests.inference.policy_helpers import ConformingPolicy

# xyz + rot6d. The rot6d rows are neither unit length nor orthogonal, like a dataset mean of
# real rotations, but Gram-Schmidt still turns them into a valid rotation.
STATE_MEAN = torch.tensor([0.30, -0.10, 0.25, 0.90, 0.20, 0.10, -0.05, 0.80, 0.20])
IDENTITY_POSE = torch.tensor([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0])


@dataclass
class CacheRawPoseStep(ProcessorStep):
    """Remember the unnormalised xyz+rot6d state the relative decode re-anchors on."""

    state: np.ndarray | None = field(default=None, init=False)

    def __call__(self, transition):
        self.state = transition[TransitionKey.OBSERVATION][OBS_STATE].detach().cpu().numpy()
        return transition

    def transform_features(self, features):
        return features


@dataclass
class ComposeRelativePoseStep(ProcessorStep):
    """Compose relative xyz+rot6d actions onto the cached state with GR00T's numpy decode."""

    source: CacheRawPoseStep | None = None

    def __call__(self, transition):
        action = transition[TransitionKey.ACTION]
        chunk = action if action.ndim == 3 else action.unsqueeze(1)
        absolute = relative_eef_to_absolute(chunk.detach().cpu().numpy(), self.source.state)
        transition = transition.copy()
        transition[TransitionKey.ACTION] = torch.from_numpy(absolute).reshape(action.shape)
        return transition

    def transform_features(self, features):
        return features


class IdentityDeltaPolicy(ConformingPolicy):
    """Predicts "stay where you are": every step is the identity relative pose."""

    def predict_action_chunk(self, batch, **kwargs):
        self.last_kwargs = kwargs
        return IDENTITY_POSE.repeat(1, self.config.chunk_size, 1)


def pose_config():
    return ACTConfig(
        input_features={
            OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(9,)),
            OBS_ENV_STATE: PolicyFeature(type=FeatureType.ENV, shape=(3,)),
        },
        output_features={ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(9,))},
        normalization_mapping={
            FeatureType.STATE: NormalizationMode.MEAN_STD,
            FeatureType.ENV: NormalizationMode.IDENTITY,
            FeatureType.ACTION: NormalizationMode.IDENTITY,
        },
        device="cpu",
        chunk_size=8,
        n_action_steps=3,
        use_vae=False,
        dim_model=32,
        n_heads=2,
        dim_feedforward=64,
        n_encoder_layers=1,
        n_decoder_layers=1,
    )


def features():
    return [
        FeatureSpec(OBS_STATE, (9,), "float32", semantics="xyz-meters-rot6d-v1"),
        FeatureSpec(OBS_ENV_STATE, (3,), "float32", semantics="radians-v1"),
        FeatureSpec("observation.images.front", (4, 5, 3), "uint8", kind="rgb", semantics="rgb-front-v1"),
    ]


@pytest.fixture
def relative_pose_deployment(tmp_path, monkeypatch):
    """A saved checkpoint whose action decode re-anchors relative rot6d actions on the state."""
    config = pose_config()
    config.input_features["observation.images.front"] = PolicyFeature(
        type=FeatureType.VISUAL, shape=(3, 4, 5)
    )
    config.save_pretrained(tmp_path)
    policy = IdentityDeltaPolicy(config)
    pre, post = make_act_pre_post_processors(config, {OBS_STATE: {"mean": STATE_MEAN, "std": torch.ones(9)}})
    pre.save_pretrained(tmp_path)
    post.save_pretrained(tmp_path)
    monkeypatch.setattr(
        serving,
        "get_policy_class",
        lambda _: SimpleNamespace(from_pretrained=lambda *args, **kwargs: policy),
    )
    load_processors = serving.make_pre_post_processors

    def with_relative_pose_decode(**kwargs):
        # The statistics come from the saved files; only the decode pair is added in memory.
        pre, post = load_processors(**kwargs)
        cache = CacheRawPoseStep()
        pre.steps.insert(0, cache)
        post.steps.append(ComposeRelativePoseStep(cache))
        return pre, post

    monkeypatch.setattr(serving, "make_pre_post_processors", with_relative_pose_decode)
    return ServerConfig(
        deployment="test",
        model=ModelConfig(str(tmp_path), device="cpu"),
        execution=ExecutionConfig(action_fps=30, warmup_calls=1),
        zenoh=ZenohConfig(listen_endpoints=["tcp/127.0.0.1:7447"]),
        semantics="xyz-meters-rot6d-v1",
        features=features(),
        action_feature=FeatureSpec(ACTION, (9,), "float32", semantics="xyz-meters-rot6d-v1"),
    )


def zeros_observation(feature_specs):
    return ObservationSnapshot(
        {feature.name: np.zeros(feature.shape, dtype=feature.dtype) for feature in feature_specs},
        0.0,
        "warmup",
        observation_id="warmup",
    )


def test_relative_rot6d_checkpoint_warms_up_on_its_saved_state_mean(relative_pose_deployment, caplog):
    runner, _ = load_deployment(relative_pose_deployment)

    warmup = warmup_observation(relative_pose_deployment.features, runner.preprocessor)
    np.testing.assert_array_equal(warmup.features[OBS_STATE], STATE_MEAN.numpy())
    chunk = runner.predict(warmup)
    assert torch.isfinite(chunk.canonical_actions).all()
    # Staying put re-encodes the mean's pose with its rotation orthonormalised.
    np.testing.assert_allclose(chunk.canonical_actions[0, :3].numpy(), STATE_MEAN[:3].numpy(), atol=1e-6)
    rows = chunk.canonical_actions[0, 3:].reshape(2, 3).numpy()
    np.testing.assert_allclose(rows @ rows.T, np.eye(2), atol=1e-6)


def test_all_zeros_warmup_decodes_relative_rot6d_to_nan(relative_pose_deployment):
    runner, _ = load_deployment(relative_pose_deployment)

    with (
        np.errstate(invalid="ignore", divide="ignore"),
        pytest.raises(ValueError, match="non-finite or non-floating actions"),
    ):
        runner.predict(zeros_observation(relative_pose_deployment.features))


def test_features_without_a_saved_mean_warm_up_on_zeros_with_a_warning(relative_pose_deployment, caplog):
    runner, _ = load_deployment(relative_pose_deployment)
    warmup = warmup_observation(relative_pose_deployment.features, runner.preprocessor)

    # IDENTITY-normalised: no statistic saved, so zeros and a warning naming the feature.
    np.testing.assert_array_equal(warmup.features[OBS_ENV_STATE], np.zeros(3, dtype=np.float32))
    assert f"Warming up '{OBS_ENV_STATE}' on zeros" in caplog.text
    assert f"no '{OBS_ENV_STATE}.mean' statistic" in caplog.text
    # Images stay constant and never warn.
    np.testing.assert_array_equal(
        warmup.features["observation.images.front"], np.zeros((4, 5, 3), dtype=np.uint8)
    )
    assert "observation.images.front" not in caplog.text
    assert f"Warming up '{OBS_STATE}'" not in caplog.text


@pytest.mark.parametrize(
    ("mean", "reason"),
    [
        (torch.ones(4), "its saved mean has 4 values, not 9"),
        (torch.full((9,), float("nan")), "its saved mean is not finite"),
    ],
)
def test_unusable_saved_means_fall_back_to_zeros_with_a_warning(mean, reason, caplog):
    pipeline = PolicyProcessorPipeline(steps=[GrootN17PackInputsStep()])
    pipeline.steps[0].load_state_dict({f"{OBS_STATE}.mean": mean})

    warmup = warmup_observation(features()[:1], pipeline)

    np.testing.assert_array_equal(warmup.features[OBS_STATE], np.zeros(9, dtype=np.float32))
    assert reason in caplog.text


def test_groot_pack_step_statistics_supply_the_state_mean():
    """GR00T saves state statistics in its input-packing step, not in a normalizer step."""
    pack = GrootN17PackInputsStep()
    # As loaded from `policy_preprocessor_step_*_groot_n1_7_pack_inputs_v1.safetensors`.
    pack.load_state_dict(
        {
            f"{OBS_STATE}.mean": STATE_MEAN.double(),
            f"{OBS_STATE}.min": STATE_MEAN - 1,
            f"{OBS_STATE}.max": STATE_MEAN + 1,
        }
    )

    warmup = warmup_observation(features()[:1], PolicyProcessorPipeline(steps=[pack]))

    state = warmup.features[OBS_STATE]
    assert state.dtype == np.float32
    np.testing.assert_allclose(state, STATE_MEAN.numpy())
