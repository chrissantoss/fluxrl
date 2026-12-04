from dataclasses import FrozenInstanceError, replace

import pytest

from fluxrl.contracts import Rollout, RolloutGroup, ScoredRollout


def rollout(request_id="r1", **kwargs):
    values = dict(
        prompt_id="p",
        group_id="g",
        request_id=request_id,
        policy_version=3,
        prompt_ids=(1, 2),
        completion_ids=(3, 4, 0),
        completion_mask=(True, True, False),
        behavior_logprobs=(-0.2, -0.3, 0.0),
        termination="eos",
        created_at_monotonic=1.0,
    )
    values.update(kwargs)
    return Rollout(**values)


def test_group_is_complete_immutable_and_single_version():
    first, second = rollout(), rollout("r2")
    group = RolloutGroup("g", "p", 3, 2, (first, second))
    assert group.rollouts[0].completion_mask == (True, True, False)
    with pytest.raises(FrozenInstanceError):
        first.policy_version = 4


@pytest.mark.parametrize(
    "members",
    [
        (),
        (rollout(),),
        (rollout(), rollout()),
        (rollout(), rollout("r2", policy_version=4)),
        (rollout(), rollout("r2", group_id="other")),
        (rollout(), rollout("r2", prompt_ids=(2, 3))),
    ],
)
def test_incomplete_duplicate_or_mixed_groups_are_rejected(members):
    with pytest.raises(ValueError):
        RolloutGroup("g", "p", 3, 2, members)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"completion_ids": ()},
        {"completion_mask": (False, False, False)},
        {"completion_mask": (True,)},
        {"completion_mask": (True, False, True)},
        {"behavior_logprobs": (float("nan"), -0.3, 0.0)},
        {"policy_version": -1},
        {"policy_version": True},
        {"completion_ids": [1, 2, 3]},
        {"termination": "unknown"},
        {"request_id": ""},
        {"prompt_ids": (-1, 2)},
    ],
)
def test_invalid_rollout_metadata_is_rejected(kwargs):
    with pytest.raises(ValueError):
        rollout(**kwargs)


def test_scoring_preserves_metadata_and_rejects_nonfinite_reward():
    item = rollout()
    assert ScoredRollout(item, 1.0).rollout is item
    with pytest.raises(ValueError):
        ScoredRollout(item, float("nan"))
    assert replace(item, termination="length").completion_ids == item.completion_ids
