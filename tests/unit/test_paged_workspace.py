import torch
from scripts.check_paged_workspace import _shared_prompt_first_tokens


def test_shared_prompt_seed_matches_decode_batch_shape():
    logits = torch.tensor([[[1.0, 3.0, 2.0], [4.0, 2.0, 7.0]]])

    token_ids = _shared_prompt_first_tokens(logits, batch_size=32)

    assert token_ids.shape == (32, 1)
    assert token_ids.dtype == torch.int64
    assert torch.equal(token_ids, torch.full((32, 1), 2, dtype=torch.int64))
