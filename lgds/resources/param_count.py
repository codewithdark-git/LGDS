"""Exact parameter arithmetic for the LGDS trainable stack (PDF Sec 5.2, Eq. 6-10).

All counts here are exact integers for the given dimensions. The only figure that
depends on the runtime model config is W_proj (d_model). At the PDF's illustrative
d_model = 2048 the total is 40,926,208, asserted in tests/test_param_counts.py.
"""
from __future__ import annotations


def params_init_projection(d_z: int = 1024) -> int:
    """phi_theta: W0 in R^{d_z x d_z} + b0."""
    return d_z * d_z + d_z


def params_backbone_projection(d_z: int = 1024, d_model: int = 2048) -> int:
    """W_proj: R^{d_z x d_model} + b_proj."""
    return d_z * d_model + d_z


def params_recursive_block(d_z: int = 1024, hidden_expansion: int = 4096) -> int:
    """f_theta: W1 (h x 2d_z) + b1 + W2 (d_z x h) + b2."""
    return hidden_expansion * (2 * d_z) + hidden_expansion + d_z * hidden_expansion + d_z


def params_decode_head(d_z: int = 1024, l_max: int = 16, vocab_size: int = 8192) -> int:
    """g_theta: W_e (l_max*d_z x d_z) + b_e + W_v (vocab_size x d_z) + b_v."""
    return (l_max * d_z) * d_z + (l_max * d_z) + vocab_size * d_z + vocab_size


def total_trainable_params(
    d_z: int = 1024,
    hidden_expansion: int = 4096,
    l_max: int = 16,
    vocab_size: int = 8192,
    d_model: int = 2048,
) -> int:
    return (
        params_backbone_projection(d_z, d_model)
        + params_init_projection(d_z)
        + params_recursive_block(d_z, hidden_expansion)
        + params_decode_head(d_z, l_max, vocab_size)
    )


# Exact figures from PDF Eq. 10 at d_model = 2048.
EXACT = {
    "backbone_projection_d2048": 2_098_176,
    "init_projection": 1_049_600,
    "recursive_block": 12_588_032,
    "decode_head": 25_190_400,
    "total_d2048": 40_926_208,
}


def assert_exact_counts(d_z: int = 1024, hidden_expansion: int = 4096,
                        l_max: int = 16, vocab_size: int = 8192, d_model: int = 2048) -> int:
    """Raise if any exact count deviates from the PDF figures. Returns the total."""
    got = {
        "backbone_projection_d2048": params_backbone_projection(d_z, d_model),
        "init_projection": params_init_projection(d_z),
        "recursive_block": params_recursive_block(d_z, hidden_expansion),
        "decode_head": params_decode_head(d_z, l_max, vocab_size),
        "total_d2048": total_trainable_params(d_z, hidden_expansion, l_max, vocab_size, d_model),
    }
    if got != EXACT:
        raise AssertionError(f"parameter count mismatch:\n  expected {EXACT}\n  got      {got}")
    return got["total_d2048"]


if __name__ == "__main__":
    total = assert_exact_counts()
    print(f"trainable params = {total} (exact, d_model=2048)")
