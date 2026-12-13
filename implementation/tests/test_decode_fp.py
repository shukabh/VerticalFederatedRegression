"""Floating-point error of R's CKKS decoding (CKKSCore.decode_i128, double-double FFT) against an exact reference.

publish.decoding_fp_error_bound states, with the code path, that the double-double slot value is within
E_dd = 2^-93.2 sqrt(N) ||v||_2 / Omega_f (<= 2^-93.2 N (q0/2) / Omega_f) of the exact x = tau(v)_k / Omega_f and that
the final rounding to double adds at most u |x|, u = 2^-53; after clipping at the public X the total is
E_dd + u X / (1 - u).  Here the decoder's output is compared with x computed in exact integer arithmetic (cos/sin
tables scaled by 2^200), for worst-case coefficients (|v_n| up to q0/2) and for a realistic release, and the a priori
bound is checked to be a small fraction of the decoding-error bound that the publication already adds."""
import math
from fractions import Fraction

import mpmath
import numpy as np
import pytest

from vfr import common as C
from vfr import dp, publish as pb

SH = 200                                         # fixed-point bits of the reference tables


@pytest.fixture(scope='module')
def ck():
    return C.make_ckks(C.CKKSParams())


@pytest.fixture(scope='module')
def tables(ck):
    N = ck.N
    mpmath.mp.prec = SH + 40
    cos_t, sin_t = [], []
    for j in range(2 * N):                     # zeta^j = exp(i pi j / N)
        a = mpmath.mpf(j) * mpmath.pi / N
        cos_t.append(int(mpmath.nint(mpmath.cos(a) * mpmath.mpf(2) ** SH)))
        sin_t.append(int(mpmath.nint(mpmath.sin(a) * mpmath.mpf(2) ** SH)))
    return cos_t, sin_t


@pytest.fixture(scope='module')
def cal(ck):
    """A real calibration at evaluation-like parameters (simulation population bounds, 16,384 rows, setting I)."""
    from vfr import data
    pop = data.population()
    ag = dp.Agreement(n_R_max=11000, n_bar_O=16384, d_R=4, d_O=6, eps_run=2.0, delta_run=1e-9, B_R=pop.B_R,
                      B_O=pop.B_O, B_y=pop.B_y, **dp.setting('I'))
    qs = list(ck.qs)
    c = dp.calibrate(ag, ck.N, qs[2], qs[3], qs[0] * qs[1], C.gadget_constants(ck))
    Omf = Fraction(c['Omega_U']) * Fraction(c['Omega_V']) * Fraction(c['Omega_u']) / (qs[2] * qs[3])
    return ag, c, Omf


def _exact_slot(v, k, N, Omf, tables):
    """x_k = sum_n v_n zeta^(n h_k) / Omega_f exactly up to N max|v| 2^-SH (h_k = 5^k mod 2N): (re, im) Fractions."""
    cos_t, sin_t = tables
    h = pow(5, k, 2 * N)
    re = im = 0
    for n, x in enumerate(v):
        j = (n * h) % (2 * N)
        re += x * cos_t[j]
        im += x * sin_t[j]
    den = Omf * (1 << SH)
    return Fraction(re) / den, Fraction(im) / den


def _decode(ck, v, Omf):
    hi = np.array([x >> 64 for x in v], dtype=np.int64)
    lo = np.array([x & ((1 << 64) - 1) for x in v], dtype=np.uint64)
    return ck.decode_i128(hi, lo, C.dd(Omf))


def _check(ck, v, Omf, tables, slots, X):
    N = ck.N
    z = _decode(ck, v, Omf)
    l2 = math.sqrt(sum(float(x) ** 2 for x in v))
    E_dd = 2.0 ** -93.2 * math.sqrt(N) * l2 / float(Omf)
    worst = 0.0
    for k in slots:
        xr, xi = _exact_slot(v, k, N, Omf, tables)
        for got, ref in ((z[k].real, xr), (z[k].imag, xi)):
            err = abs(Fraction(float(got)) - ref)
            bound = E_dd + pb.U_D * abs(float(ref)) * (1 + 1e-9)
            assert err <= bound, (k, float(err), bound)
            # after clipping at X, the a-priori form
            cx = min(max(Fraction(float(got)), -Fraction(X)), Fraction(X))
            cr = min(max(ref, -Fraction(X)), Fraction(X))
            assert abs(cx - cr) <= E_dd + pb.U_D * X / (1 - pb.U_D)
            worst = max(worst, float(err) / bound)
    return worst


def test_decode_fp_worst_case_coefficients(ck, tables, cal):
    """|v_n| uniform up to q0/2 (the largest a centred decryption modulo q0 can give)."""
    ag, c, Omf = cal
    q0 = int(ck.qs[0]) * int(ck.qs[1])
    rng = np.random.default_rng(7)
    v = [int(x) for x in (rng.integers(-2 ** 62, 2 ** 62, ck.N, dtype=np.int64))]
    v = [(x * (q0 // 2 ** 63)) + int(rng.integers(0, 2 ** 40)) for x in v]       # spread over (-q0/2, q0/2)
    assert max(abs(x) for x in v) < q0 // 2
    _check(ck, v, Omf, tables, slots=[0, 1, 37, 4095], X=2.0 ** 80)


def test_decode_fp_realistic_release(ck, tables, cal):
    """Encoded statistics (|z| up to 1e6 in 63 slots) plus coefficient noise of s.d. sigma_c, as R decrypts."""
    ag, c, Omf = cal
    N = ck.N
    rng = np.random.default_rng(8)
    zz = np.zeros(N // 2)
    zz[:63] = rng.uniform(-1e6, 1e6, 63)
    v = list(ck.encode_coeffs(zz, C.dd(Omf)))
    sc = c['releases']['2']['sigma_c']
    g = rng.standard_normal(N)
    v = [int(x) + (int(round(gi * 2 ** 40)) * int(sc)) // 2 ** 40 for x, gi in zip(v, g)]
    X = pb.clip_bound(ag, {'1': c['releases']['1']['sigma_slot'], '2': c['releases']['2']['sigma_slot'],
                           'yy': c['releases']['2']['sigma_slot']})
    _check(ck, v, Omf, tables, slots=[0, 5, 62, 63, 1000], X=X)


def test_fp_bound_is_small_against_decoding_bound(cal):
    """The a-priori floating-point bound at the clipping level is < 2% of decoding_error_bound, so adding it to
    dec_err (publish_from_run) changes the publication's sensitivity by a negligible amount."""
    ag, c, Omf = cal
    sig = {'1': c['releases']['1']['sigma_slot'], '2': c['releases']['2']['sigma_slot'],
           'yy': c['releases']['2']['sigma_slot']}
    X = pb.clip_bound(ag, sig)
    assert X >= ag.n_R_max * max(ag.B_R, ag.B_O, ag.B_y) ** 2 + 2 ** 20 * max(sig.values())
    fp = pb.decoding_fp_error_bound(c, X)
    de = pb.decoding_error_bound(c)
    assert 0 < fp < 0.02 * de, (fp, de)


def test_publish_clips_only_beyond_the_public_level(cal):
    ag, c, Omf = cal
    sig = {'1': 400.0, '2': 300.0, 'yy': 300.0}
    X = pb.clip_bound(ag, sig)
    v = np.array([1.0, -X * 3, X / 2, X * 1.5])
    out = pb.clip_values(v, X)
    assert list(out) == [1.0, -X, X / 2, X]
