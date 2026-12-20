from unittest.mock import Mock

import pytest
import torch
from scripts import check_paged_workspace as workspace

from pagedcore.engine_types import RequestId


def test_shared_prompt_seed_matches_decode_batch_shape():
    logits = torch.tensor([[[1.0, 3.0, 2.0], [4.0, 2.0, 7.0]]])

    token_ids = workspace._shared_prompt_first_tokens(logits, batch_size=32)

    assert token_ids.shape == (32, 1)
    assert token_ids.dtype == torch.int64
    assert torch.equal(token_ids, torch.full((32, 1), 2, dtype=torch.int64))


def test_interrupted_decode_retains_dispatched_step_count(monkeypatch, capsys):
    logits = torch.tensor([[[1.0, 4.0]], [[5.0, 2.0]]])
    decode = Mock(side_effect=[logits, logits, KeyboardInterrupt])
    monkeypatch.setattr(workspace, "decode_paged", decode)
    record = {"decode_steps": 5}

    with pytest.raises(KeyboardInterrupt):
        workspace._decode_to_output_limit(
            torch.zeros((2, 1), dtype=torch.long),
            Mock(),
            Mock(),
            (RequestId("first"), RequestId("second")),
            record,
        )

    assert record["decode_steps_dispatched"] == 2
    assert torch.equal(decode.call_args.args[0], torch.tensor([[1], [0]]))
    printed = capsys.readouterr().out
    assert "Decode steps dispatched 2/5" in printed
    assert "Decode steps dispatched 3/5" not in printed
