import torch

from src.teleportation.adapters.base import make_attention_candidate


def test_gqa_candidate_uses_query_and_kv_dimensions():
    # Four query heads share two KV heads; each group uses one matching transform.
    candidate = make_attention_candidate((4, 2, 8, False, "interleaved"), 0.5, 1.5, 7, 1)
    assert candidate["M_q"].shape == (32, 32)
    assert candidate["M_k"].shape == (16, 16)
    assert torch.allclose(candidate["M_q"] @ candidate["M_q_inv"], torch.eye(32), atol=1e-5)
    assert torch.allclose(candidate["M_k"] @ candidate["M_k_inv"], torch.eye(16), atol=1e-5)


def test_split_half_rope_candidate_is_invertible():
    candidate = make_attention_candidate((2, 2, 8, True, "half"), 0.8, 1.2, 5, 1)
    identity = torch.eye(16)
    assert torch.allclose(candidate["M_q"] @ candidate["M_q_inv"], identity, atol=1e-5)
