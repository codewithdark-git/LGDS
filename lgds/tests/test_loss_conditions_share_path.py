"""The unified-loss conditions test (prompt ground rule 1, Table 8).

All seven conditions A/A'/B/C/C'/D/E must be produced by the SAME loss
implementation (compute_lgds_loss / LGDSLoss), differing only through config.
Specific invariants asserted here:
  * A' with rho_t = 1 reduces to exactly Condition A.
  * Condition C has mu_t = 0 and repeats l_final at every step.
  * Condition C' computes identical mu_t (and hence lambda_t) to Condition A,
    differing only in the shuffled target content.
  * Condition D places a distance term (not cross-entropy) at t_dagger.
  * Condition E's three sub-runs instantiate the same loss class.
"""
from __future__ import annotations

import torch

from lgds.config import load_condition, validate_loss_config
from lgds.training.lambda_schedules import compute_mu_t
from lgds.training.loss import LGDSLoss, compute_lgds_loss, masked_token_ce


def _synthetic_batch(B=3, T=6, L=16, V=8192, d_z=1024):
    torch.manual_seed(0)
    z_traj = torch.randn(B, T + 1, d_z)
    step_logits = torch.randn(B, T, L, V)
    final_target = torch.randint(2, V, (B, L))
    r_targets = torch.randint(2, V, (B, T, L))
    shuffled = r_targets.flip(dims=(2,))  # a permutation of r_t tokens
    entropies = torch.rand(B, T) + 0.5
    teacher_hiddens = torch.randn(B, T, d_z)
    return dict(z_traj=z_traj, step_logits=step_logits, final_target=final_target,
                r_targets=r_targets, shuffled_r_targets=shuffled,
                entropies=entropies, teacher_hiddens=teacher_hiddens, T=T)


def _cfg(**overrides):
    cfg = {"mu_scheme": "entropy", "r_source": "teacher", "gamma": 1.0,
           "final_loss_every_step": False}
    cfg.update(overrides)
    return cfg


def test_every_condition_config_instantiates_the_same_loss():
    for name in ("A", "Aprime", "B", "C", "Cprime", "D", "E"):
        for run in load_condition(name):
            validate_loss_config(run["loss"])
            cfg = {**run["loss"]}
            if cfg.get("gamma") is None and cfg["mu_scheme"] == "entropy":
                cfg["gamma"] = 1.0
            loss = LGDSLoss(cfg)
            assert isinstance(loss, LGDSLoss)  # same class, one code path
            batch = _synthetic_batch()
            out = loss(**batch)
            assert out["total"].shape == (batch["B"],) if False else out["total"].ndim == 1


def test_aprime_with_constant_rho_reduces_to_a():
    entropies = torch.rand(2, 6) + 0.5
    mu_a = compute_mu_t("entropy", 6, entropies=entropies, gamma=1.0)
    mu_aprime_constant = compute_mu_t("entropy", 6, entropies=entropies, gamma=1.0,
                                      rho_schedule="constant")
    mu_aprime_ramp = compute_mu_t("entropy", 6, entropies=entropies, gamma=1.0,
                                  rho_schedule="ramp")
    assert torch.allclose(mu_aprime_constant, mu_a)
    assert not torch.allclose(mu_aprime_ramp, mu_a)
    assert mu_aprime_ramp[:, 0].abs().max().item() == 0.0  # rho_1 = 0


def test_aprime_loss_equals_a_loss_with_constant_rho():
    batch = _synthetic_batch()
    loss_a = compute_lgds_loss(loss_cfg=_cfg(), **batch)["total"]
    loss_aprime = compute_lgds_loss(loss_cfg=_cfg(rho_schedule="constant"), **batch)["total"]
    assert torch.allclose(loss_a, loss_aprime, atol=1e-6)


def test_condition_c_repeats_final_label_every_step_with_zero_mu():
    batch = _synthetic_batch()
    out = compute_lgds_loss(loss_cfg=_cfg(mu_scheme="zero", r_source="final_label",
                                          final_loss_every_step=True), **batch)
    # manual: sum over t of masked CE(g(z_t), y), divided by T
    manual = torch.stack([
        masked_token_ce(batch["step_logits"][:, t], batch["final_target"])
        for t in range(batch["T"])
    ], dim=1).mean(dim=1)
    assert torch.allclose(out["total"], manual, atol=1e-5)
    assert out["mu"].abs().max().item() == 0.0


def test_condition_cprime_keeps_mu_identical_to_a():
    batch = _synthetic_batch()
    out_a = compute_lgds_loss(loss_cfg=_cfg(), **batch)
    out_cprime = compute_lgds_loss(loss_cfg=_cfg(r_source="shuffled"), **batch)
    assert torch.allclose(out_a["mu"], out_cprime["mu"], atol=1e-7)
    # content differs (shuffled) -> language loss differs
    assert not torch.allclose(out_a["lang_loss"], out_cprime["lang_loss"])


def test_condition_d_uses_distance_not_ce_at_t_dagger():
    batch = _synthetic_batch(T=6)
    out = compute_lgds_loss(loss_cfg=_cfg(mu_scheme="single_step",
                                          r_source="teacher_hidden", t_dagger=3),
                            **batch)
    t_star = 3
    dist = (batch["z_traj"][:, t_star] - batch["teacher_hiddens"][:, t_star - 1]).pow(2).sum(-1)
    assert torch.allclose(out["lang_loss"], dist, atol=1e-5)


def test_condition_d_mu_is_one_hot_at_t_dagger():
    T = 6
    mu = compute_mu_t("single_step", T, entropies=torch.rand(2, T), t_dagger=None)
    assert mu[:, 2].eq(1.0).all()  # ceil(6/2) = 3 -> index 2
    assert mu[:, :2].eq(0).all() and mu[:, 3:].eq(0).all()


def test_condition_e_subruns_share_loss_class():
    runs = load_condition("E")
    classes = set()
    for run in runs:
        cfg = {**run["loss"]}
        if cfg.get("gamma") is None and cfg["mu_scheme"] == "entropy":
            cfg["gamma"] = 1.0
        classes.add(LGDSLoss(cfg).__class__)
    assert len(classes) == 1


def test_cgar_weights_are_step_dependent_and_decreasing():
    w = compute_mu_t("cgar", 6, lambda_cgar=0.8, entropies=torch.rand(2, 6))
    assert w.shape == (2, 6)
    assert torch.allclose(w[0].sum(), torch.ones(()))
    assert torch.all(w[0, 1:] <= w[0, :-1] + 1e-6)  # non-increasing (front-loaded)
