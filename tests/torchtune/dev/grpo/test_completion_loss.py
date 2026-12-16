# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import math

import pytest
import torch
from torchtune.dev.grpo.loss import GRPOCompletionLoss


def test_opposite_ratios_do_not_cancel():
    old = torch.full((2, 3), -2.0)
    policy = old.clone()
    policy[0, :2] += math.log(2) / 2
    policy[1, 0] -= math.log(2)
    mask = torch.tensor([[True, True, False], [True, False, False]])
    advantages = torch.tensor([1.0, -1.0])
    loss, policy_loss, kl, ratio, clipped = GRPOCompletionLoss(kl_coeff=1.0)(
        old, policy, old, advantages, mask
    )
    assert ratio.item() == pytest.approx(1.25)
    assert clipped.item() == pytest.approx(1.0)
    assert policy_loss.item() == pytest.approx(0.1)
    assert kl.item() == pytest.approx(0.25)
    assert loss.item() == pytest.approx(0.15)


def test_batch_matches_individual_completions_and_gradients():
    old = torch.full((3, 3), -2.0)
    policy = torch.tensor(
        [[-2.01, -2.04, -7.0], [-2.07, -9.0, -9.0], [-3.0, -3.0, -3.0]],
        requires_grad=True,
    )
    mask = torch.tensor([[1, 1, 0], [1, 0, 0], [0, 0, 0]], dtype=torch.bool)
    advantages = torch.tensor([1.0, -0.5, 10.0])
    criterion = GRPOCompletionLoss()
    batched = criterion(old, policy, old, advantages, mask)
    individual = [
        criterion(
            old[i : i + 1, :n],
            policy[i : i + 1, :n],
            old[i : i + 1, :n],
            advantages[i : i + 1],
            mask[i : i + 1, :n],
        )
        for i, n in enumerate([2, 1])
    ]
    expected = torch.stack([torch.stack(row) for row in individual]).mean(0)
    torch.testing.assert_close(torch.stack(batched), expected)
    actual_grad = torch.autograd.grad(batched[0], policy)[0]
    expected_grad = torch.autograd.grad(expected[0], policy)[0]
    torch.testing.assert_close(actual_grad, expected_grad)
    assert not actual_grad[~mask].any()


def test_all_padding_has_zero_loss_and_gradient():
    policy = torch.full((2, 3), -2.0, requires_grad=True)
    old = policy.detach()
    outputs = GRPOCompletionLoss()(
        old, policy, old, torch.ones(2), torch.zeros_like(policy, dtype=torch.bool)
    )
    assert torch.stack(outputs).eq(0).all()
    outputs[0].backward()
    assert not policy.grad.any()


def test_omitted_mask_includes_every_token():
    old = torch.full((2, 3), -2.0)
    policy = old + 0.01
    criterion = GRPOCompletionLoss()
    args = old, policy, old, torch.tensor([1.0, -1.0])
    torch.testing.assert_close(
        criterion(*args), criterion(*args, torch.ones_like(old, dtype=torch.bool))
    )
