# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import runpy
from unittest.mock import Mock

import pytest
import torch
from torch.utils.data import DataLoader, DistributedSampler
from torchtune import training


@pytest.mark.parametrize(
    "recipe, name",
    [
        ("single_device", "KDRecipeSingleDevice"),
        ("distributed", "KDRecipeDistributed"),
    ],
)
def test_kd_accumulation_matches_full_batch(recipe, name, monkeypatch):
    """One optimizer step should weight tokens equally despite uneven padding."""
    recipe_cls = runpy.run_path(f"recipes/knowledge_distillation_{recipe}.py")[name]
    monkeypatch.setattr(training, "cleanup_before_training", lambda: None)
    # A single rank, so the sum across ranks is the identity.
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda value: None)

    labels = torch.tensor([[1, -100, -100], [0, 1, 1]])
    data = [{"labels": row} for row in labels]
    sampler = DistributedSampler(data, num_replicas=1, rank=0, shuffle=False)
    model = torch.nn.Linear(1, 2, bias=False)
    with torch.no_grad():
        model.weight.copy_(torch.tensor([[0.25], [-0.25]]))
    loss_fn = torch.nn.CrossEntropyLoss()
    ratio = 0.25

    def losses(batch):
        targets = batch["labels"].flatten()
        logits = model(torch.ones(len(targets), 1))
        teacher_targets = targets.masked_fill(targets != -100, 0)
        return loss_fn(logits, targets), loss_fn(logits, teacher_targets)

    # Compare against one update on the entire batch, with the same initial model.
    class_loss, kd_loss = losses({"labels": labels})
    loss = (1 - ratio) * class_loss + ratio * kd_loss
    (gradient,) = torch.autograd.grad(loss, model.weight)
    expected = model.weight.detach() - gradient

    run = Mock(
        rank=0,
        world_size=1,
        global_step=0,
        epochs_run=0,
        total_epochs=1,
        max_steps_per_epoch=1,
        save_every_n_steps=1,
        profiler_profile_memory=False,
        _device=torch.device("cpu"),
        _is_rank_zero=True,
        _log_every_n_steps=1,
        _log_peak_memory_stats=False,
        _clip_grad_norm=None,
        _model=model,
        _optimizer=torch.optim.SGD(model.parameters(), lr=1.0),
        _loss_fn=loss_fn,
        _loss_step=losses,
        _kd_ratio=ratio,
        _steps_per_epoch=1,
        _gradient_accumulation_steps=2,
        _dataloader=DataLoader(data, sampler=sampler),
    )
    recipe_cls.train(run)

    torch.testing.assert_close(model.weight, expected)
    metrics = run._metric_logger.log_dict.call_args.args[0]
    assert metrics["loss"] == pytest.approx(loss.item())
    assert metrics["class_loss"] == pytest.approx(class_loss.item())
    assert metrics["kd_loss"] == pytest.approx(kd_loss.item())
