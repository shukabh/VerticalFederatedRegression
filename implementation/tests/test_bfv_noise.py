"""Sanity check (not a proof) of the worst-case bound on the PSI replies' BFV evaluation noise for OpenFHE 1.5.1
(crypto proofs, Part A, Proposition "The reply's evaluation noise in OpenFHE 1.5.1" and its corollary; numbers from
experiments/proofs_check/bpsi_openfhe.py).  Runs the implementation's evaluation at the PSI parameters on random
windows and random coefficients in [0, t), and compares the measured noise with the bound."""
import importlib.util
import math
import os

import numpy as np

from vfr import psi
from vfr import vfr_native as vn

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.normpath(os.path.join(HERE, '..', '..', 'experiments', 'proofs_check', 'bpsi_openfhe.py'))


def _bound_module():
    spec = importlib.util.spec_from_file_location('bpsi_openfhe', SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _openfhe_bound(mod):
    E = mod.Fr(mod.B_e + mod.t)
    for j in range(3):
        E, _ = mod.product_openfhe(E, j)
    N, t, D = mod.N, mod.t, mod.D
    return D * (mod.Fr(N) * t * E + t * (mod.Fr(N) * t / 2 + mod.Fr(1, 2))) + mod.Fr(t) * (D + 3) / 2 + t


def test_bfv_reply_noise_below_openfhe_bound():
    pp = psi.PSIParams()
    mod = _bound_module()
    b = vn.BFVCore(int(math.log2(pp.N_B)), pp.t, pp.bfv_depth, True)
    # the bound is computed for exactly this chain
    assert [int(q) for q in b.moduli()] == mod.Q_PRIMES
    assert pp.t == mod.t and pp.N_B == mod.N and pp.d_cap == mod.D and pp.reply_towers == mod.REPLY_TOWERS
    k = b.keygen()
    pkb, rkb = b.public_bytes(k)
    b.load_public(pkb, rkb)
    rng = np.random.default_rng(20261208)
    D = pp.d_cap
    q = rng.integers(0, pp.t, pp.N_B, dtype=np.uint64)
    cts = [b.encrypt_sym(k, w) for w in psi.window_values(q, pp.windows(D), pp.t)]
    P = b.compute_powers(cts, D)
    Sc = rng.integers(0, pp.t, (D + 1, pp.N_B), dtype=np.uint64)
    Qc = rng.integers(0, pp.t, (D + 1, pp.N_B), dtype=np.uint64)
    s, qq = b.eval_partition(P, Sc, Qc)
    bound_log2 = math.log2(_openfhe_bound(mod))          # 264.58
    for ct in (s, qq):
        # noise against round(Q m / t): differs from the proofs' noise (against floor(Q/t) m, m centred) by < 2t
        meas = b._test_noise_log2(k, b.ct_bytes(ct))
        assert meas < bound_log2 - 10, (meas, bound_log2)
        # after the switch to q': the rounding terms (sup-norm <= (1 + N)/2 per switch) and a plaintext term
        assert b._test_noise_log2(k, b.compress_bytes(ct, pp.reply_towers)) < math.log2((1 + pp.N_B) / 2 + 4)
        # decryption is still exact
        assert bound_log2 < math.log2(math.prod(mod.Q_PRIMES) / (2 * pp.t))
