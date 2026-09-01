"""Exact parameter-count tests (prompt Sec 2, PDF Sec 5.2 Eq. 6-10).

Assertions are against exact integers; any deviation fails. Also verifies the
detached-gradient recursion of PDF Def 3.1 in the assembled stack.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
import pytest

from lgds.models.decode_head import DecodeHead
from lgds.models.init_projection import InitProjection
from lgds.models.lgds_stack import LGDSStack
from lgds.models.recursive_block import RecursiveBlock
from lgds.resources.param_count import (
    EXACT,
    assert_exact_counts,
    params_backbone_projection,
    params_decode_head,
    params_init_projection,
    params_recursive_block,
    total_trainable_params,
)


def count_params(module) -> int:
    return sum(p.numel() for p in module.parameters())


def test_pure_arithmetic_matches_exact_figures():
    assert assert_exact_counts() == EXACT["total_d2048"]
    assert params_init_projection() == EXACT["init_projection"]
    assert params_backbone_projection(d_model=2048) == EXACT["backbone_projection_d2048"]
    assert params_recursive_block() == EXACT["recursive_block"]
    assert params_decode_head() == EXACT["decode_head"]
    assert total_trainable_params(d_model=2048) == EXACT["total_d2048"]


def test_init_projection_module_counts():
    m = InitProjection(d_z=1024, d_model=2048)
    assert count_params(m) == EXACT["init_projection"] + EXACT["backbone_projection_d2048"]


def test_recursive_block_module_count():
    m = RecursiveBlock(d_z=1024, hidden_expansion=4096)
    assert count_params(m) == EXACT["recursive_block"]


def test_decode_head_module_count():
    m = DecodeHead(d_z=1024, l_max=16, vocab_size=8192)
    assert count_params(m) == EXACT["decode_head"]


def test_stack_total_at_d2048():
    stack = LGDSStack(d_model=2048)
    assert count_params(stack) == EXACT["total_d2048"]


def test_stack_forward_shapes():
    stack = LGDSStack(d_model=2048, detach_inputs=True)
    x = torch.randn(2, 2048)
    z_traj, logits = stack(x, t_max=6)
    assert len(z_traj) == 7
    assert all(z.shape == (2, 1024) for z in z_traj)
    assert len(logits) == 6
    assert all(l.shape == (2, 16, 8192) for l in logits)


def test_detached_gradients_sever_late_step_path_to_init():
    """PDF Def 3.1: under detachment, a late-step loss must not backprop through
    the recursion chain into phi_theta/W_proj (no product of Jacobians)."""
    torch.manual_seed(0)
    stack = LGDSStack(d_model=64, d_z=32, hidden_expansion=128, l_max=4, vocab_size=32)
    x = torch.randn(2, 64)
    target = torch.randint(0, 32, (2, 4))
    _, logits = stack(x, t_max=6)
    loss = F.cross_entropy(logits[-1].transpose(1, 2), target)
    loss.backward()
    g = stack.init_projection.w0.weight.grad
    # Detachment severs the graph: w0 is not reached at all -> grad stays None.
    assert g is None or g.abs().sum().item() == pytest.approx(0.0, abs=1e-6)


def test_undetached_gradients_flow_through_chain():
    """Proposition 4.3 regime (detach off): the same late-step loss reaches phi."""
    torch.manual_seed(0)
    stack = LGDSStack(d_model=64, d_z=32, hidden_expansion=128, l_max=4, vocab_size=32,
                      detach_inputs=False)
    x = torch.randn(2, 64)
    target = torch.randint(0, 32, (2, 4))
    _, logits = stack(x, t_max=6)
    loss = F.cross_entropy(logits[-1].transpose(1, 2), target)
    loss.backward()
    g = stack.init_projection.w0.weight.grad
    assert g is not None
    assert g.abs().sum().item() > 1e-6


def test_first_step_loss_trains_init():
    """phi_theta must remain trainable: a step-1 loss reaches W0 under detachment."""
    torch.manual_seed(0)
    stack = LGDSStack(d_model=64, d_z=32, hidden_expansion=128, l_max=4, vocab_size=32)
    x = torch.randn(2, 64)
    target = torch.randint(0, 32, (2, 4))
    _, logits = stack(x, t_max=6)
    loss = F.cross_entropy(logits[0].transpose(1, 2), target)
    loss.backward()
    g = stack.init_projection.w0.weight.grad
    assert g is not None
    assert g.abs().sum().item() > 1e-6
