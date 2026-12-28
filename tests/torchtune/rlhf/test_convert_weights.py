# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import pytest
import torch

from torchtune.rlhf.utils import reward_hf_to_tune

_DIM = 4
_NUM_HEADS = 2
_NUM_KV_HEADS = 2
_VOCAB_SIZE = 8
_HIDDEN_DIM = 8


def _hf_reward_state_dict(*, include_inv_freq: bool, inv_freq_first: bool = False):
    embed = torch.arange(_VOCAB_SIZE * _DIM, dtype=torch.float32).reshape(
        _VOCAB_SIZE, _DIM
    )
    inv_freq = torch.tensor([9.0, 9.0])
    sd = {
        "model.embed_tokens.weight": embed.clone(),
        "model.layers.0.self_attn.q_proj.weight": torch.arange(
            _DIM * _DIM, dtype=torch.float32
        ).reshape(_DIM, _DIM),
        "model.layers.0.self_attn.k_proj.weight": torch.arange(
            _DIM * _DIM, dtype=torch.float32
        ).reshape(_DIM, _DIM)
        + 16,
        "model.layers.0.self_attn.v_proj.weight": torch.arange(
            _DIM * _DIM, dtype=torch.float32
        ).reshape(_DIM, _DIM)
        + 32,
        "model.layers.0.self_attn.o_proj.weight": torch.arange(
            _DIM * _DIM, dtype=torch.float32
        ).reshape(_DIM, _DIM)
        + 48,
        "model.layers.0.mlp.gate_proj.weight": torch.arange(
            _HIDDEN_DIM * _DIM, dtype=torch.float32
        ).reshape(_HIDDEN_DIM, _DIM),
        "model.layers.0.mlp.up_proj.weight": torch.arange(
            _HIDDEN_DIM * _DIM, dtype=torch.float32
        ).reshape(_HIDDEN_DIM, _DIM)
        + 32,
        "model.layers.0.mlp.down_proj.weight": torch.arange(
            _DIM * _HIDDEN_DIM, dtype=torch.float32
        ).reshape(_DIM, _HIDDEN_DIM),
        "model.layers.0.input_layernorm.weight": torch.ones(_DIM),
        "model.layers.0.post_attention_layernorm.weight": torch.ones(_DIM) * 2,
        "model.norm.weight": torch.ones(_DIM),
        "score.weight": torch.ones(1, _DIM),
        "score.bias": torch.ones(1),
    }
    if include_inv_freq:
        inv_item = (
            "model.layers.0.self_attn.rotary_emb.inv_freq",
            inv_freq.clone(),
        )
        if inv_freq_first:
            sd = {inv_item[0]: inv_item[1], **sd}
        else:
            # Insert immediately after the embedding so a failed skip overwrites it.
            items = list(sd.items())
            sd = dict(items[:1] + [inv_item] + items[1:])
    return sd, embed, inv_freq


class TestRewardHFToTune:
    def test_conversion_without_inv_freq_preserves_embeddings(self):
        sd, embed, _ = _hf_reward_state_dict(include_inv_freq=False)
        converted = reward_hf_to_tune(
            sd, num_heads=_NUM_HEADS, num_kv_heads=_NUM_KV_HEADS, dim=_DIM
        )
        assert torch.equal(converted["tok_embeddings.weight"], embed)
        assert "score.bias" not in converted
        assert converted["output.weight"].shape == (1, _DIM)

    @pytest.mark.parametrize("inv_freq_first", [False, True])
    def test_skips_rotary_inv_freq_without_overwriting_weights(self, inv_freq_first):
        sd, embed, inv_freq = _hf_reward_state_dict(
            include_inv_freq=True, inv_freq_first=inv_freq_first
        )
        converted = reward_hf_to_tune(
            sd, num_heads=_NUM_HEADS, num_kv_heads=_NUM_KV_HEADS, dim=_DIM
        )

        assert torch.equal(converted["tok_embeddings.weight"], embed)
        assert not torch.equal(converted["tok_embeddings.weight"], inv_freq)
        assert all("inv_freq" not in key for key in converted)
        # One mapped weight per HF tensor except skipped inv_freq and score.bias.
        assert len(converted) == len(sd) - 2
