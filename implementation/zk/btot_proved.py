"""B_tot with R's key material bounded only by what the key proof proves (single-key design).

vfr/btot.py bounds every error term under model (M5) of the proofs (Part A): s and every key error are random,
independent of what they multiply (s = s_R + s_O, e_rk = e_rk,R + e_rk,O in the threshold design).  In the single-key
design R generates s, e_pk and every e_rk alone; a malicious R picks them, and the key proof (zk/keys_zk.py) only
guarantees

    s in {-1,0,1}^N with ||s||_2^2 = HW(s) <= Hs,   ||e||_inf <= B_e and ||e||_2 <= beta_2 = sqrt(B2e) for every key error.

This module re-evaluates the term bounds of vfr.btot.bounds in three models:

  'threshold'  the earlier two-party key (vfr.btot with v_s = 4/3, n_key = 2; tested to reproduce it);
  'single'     single key, honest R (vfr.btot's default since A27; tested to reproduce it);
  'proved'     single key, adversarial key material within the proved bounds.

The 'proved' model uses one rule, valid for any vector x chosen before or after the linear map beta it enters:
||beta x|| <= ||beta||_op ||x||_2 <= ||beta||_F ||x||_2.  The analysis bounds the same quantity for random x by
||beta||_F sigma tau_t (Hanson-Wright / Corollary polyhkz), so every factor sigma tau_t (or sqrt(v) tau_t) of R's
key material is replaced by the proved l2 norm of everything of R's that enters the term:
  * T2, T4, T5, T8 (roundings times s):  sqrt(v_s) tau_t -> sqrt(Hs);  canonical norm of s -> ||s||_1 <= Hs;
  * T3 (key-switching errors of the L dnum rotation-key digits of an EvalSum):  sigma_rk tau_t + mean
        -> sqrt(L dnum) beta_2  (the concatenated adversarial error vector; the random model had independent digits);
  * T8 (key-switch spill): sigma_rk tp + mean -> beta_2;
  * T6 (e_pk u + e0 + e1 s): Corollary polyhkz holds for FIXED (e_pk, s) and random (u, e0, e1), which are O's
        coins, so it applies with ||e_pk||_2 <= beta_2, cann(e_pk) <= ||e_pk||_1 <= min(N B_e, sqrt(N) beta_2),
        ||s||_2 <= sqrt(Hs), cann(s) <= ||s||_1 <= Hs.  This term is rigorous as stated.
T1 (R's upload encryption errors) and T7 are unchanged: the key proof does not cover R's uploads (R is honest-but-
curious there, as in the paper).
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace
from math import log, sqrt

from vfr import btot as bt
from vfr.btot import CircuitParams, entry_counts, gamma_E


def proved_bounds_from_params(N: int, zkp=None):
    """(B_e, beta_2, Hs) proved by the key proof with ZKParams zkp (defaults: B_e = 27, B2e = 1.25 N 3.2^2, Hs = 0.7 N).
    Without an l2 proof beta_2 = sqrt(N) B_e; without a weight bound Hs = N."""
    from .keys_zk import ZKParams
    zkp = zkp or ZKParams()
    B2e = zkp.B2e(N)
    beta2 = sqrt(B2e) if B2e > 0 else sqrt(N) * zkp.B_e
    Hs = zkp.Hs(N) or N
    return zkp.B_e, min(beta2, sqrt(N) * zkp.B_e), Hs


def bounds(cp: CircuitParams, stage, joint: bool, variant: str = 'A', fresh: bool = True, model: str = 'threshold',
           B_e: float | None = None, beta2: float | None = None, Hs: float | None = None):
    """Term bounds T1..T8 of vfr.btot.bounds under `model` (see the module docstring)."""
    N, L, sig_e = cp.N, cp.L, cp.sigma_e
    v_u = cp.v_u
    if model == 'threshold':
        v_s, v_rk, me_k, n_pk = 4 / 3, 2 * sig_e ** 2, 2 * cp.mu_e, 2
    elif model in ('single', 'proved'):
        v_s, v_rk, me_k, n_pk = 2 / 3, sig_e ** 2, cp.mu_e, 1
    else:
        raise ValueError(model)
    adv = model == 'proved'
    if adv:
        if B_e is None or beta2 is None or Hs is None:
            B_e, beta2, Hs = proved_bounds_from_params(N)
        sHs = sqrt(Hs)
    nE = entry_counts(cp.d_R, cp.d_O, joint, cp.fullrecord)[stage]
    Gam = gamma_E(cp, stage, joint)
    m = cp.m
    t = log(cp.n_ev / cp.delta_B)
    tt = 1 + sqrt(2 * t)
    lnN = log(2 * N * cp.n_ev / cp.delta_B)
    sq = sqrt(2 / N)
    mu = cp.Omega_u / cp.q1
    vsU = (2 * cp.k_digit_A if variant == 'A' else 2 * cp.k_digit_C) if cp.varsigma_up is None else cp.varsigma_up
    vsD = 2 * cp.k_P if cp.varsigma_down is None else cp.varsigma_down
    QtP = (cp.Qtilde_max_A if variant == 'A' else cp.Qtilde_max_C) / cp.P
    dnum = cp.dnum_A if variant == 'A' else cp.dnum_C
    me = cp.mu_e
    # R's key material: "sqrt(v) tau" factors (random) or proved l2 norms (adversarial)
    s_tau = sHs if adv else sqrt(v_s) * tt                    # ||s|| through a linear map with Frobenius norm 1
    s2 = sHs if adv else sqrt(v_s) * (sqrt(N) + sqrt(2 * t))  # ||s||_2
    scan = Hs if adv else sqrt(2 * v_s * N * lnN)             # canonical norm of s
    if adv:
        epk2 = beta2
        epk_can = min(N * B_e, sqrt(N) * beta2)
        ks_key = sqrt(L * dnum) * beta2
    else:
        epk_can = sqrt(2 * n_pk * sig_e ** 2 * N * lnN) + n_pk * me * N
        epk2 = sqrt(n_pk) * sig_e * (sqrt(N) + sqrt(2 * t)) + n_pk * me * sqrt(N)
        ks_key = sqrt(v_rk) * tt + me_k * sqrt(N * L * dnum)
    rd_det = (N / 2) * sum(2 ** ((L - 1 - i) / 2) for i in range(L))
    T = {}
    mV = cp.Omega_V * sq * sqrt(cp.n_bar * Gam) + sqrt(nE * m * N) / 2
    T['T1'] = sq * mu * (N / 2) / cp.q2 * sqrt(2) * mV * (sig_e * tt + me * sqrt(N * m))
    if variant == 'A':
        T['T2'] = sq * mu * (N / 2) * (sqrt(nE / 2) + sqrt(2 * nE) * (sqrt(N) / 2) * s_tau)
        T['T3'] = sq * mu * sqrt(nE * L * dnum) * vsU * N ** 1.5 / 2 * QtP * ks_key
        T['T4'] = sq * mu * sqrt(nE) * (rd_det + L * N ** 1.5 / 2 * s_tau) * vsD
        T['T5'] = nE * sqrt(N) / 2 + nE * (N / 2) * s_tau
    elif variant == 'C':
        T['T2'] = sq * mu * (sqrt(nE) * N / 2 + 0.5 * sqrt(N) * scan * (sqrt(nE) + sqrt(2 * t)))
        T['T3+T4'] = (sq * sqrt(nE * L * dnum) * vsU * N ** 1.5 / 2 * QtP * ks_key
                      + sq * sqrt(nE) * (rd_det + L * N ** 1.5 / 2 * s_tau) * vsD) * mu / cp.q2
        T['T5'] = 0.5 * (sqrt(N) + sqrt(N) * s2 + sqrt(2 * t) * (1 + scan))
    else:
        raise ValueError(variant)
    T['T6'] = (sqrt(N * (v_u * epk2 ** 2 + sig_e ** 2 + sig_e ** 2 * s2 ** 2))
               + sqrt(2 * t * (v_u * epk_can ** 2 + sig_e ** 2 + sig_e ** 2 * scan ** 2))
               + me * sqrt(N) * (1 + scan)) if fresh else 0.0
    T['T7'] = sqrt(N) / 2
    tp = 1 + sqrt(2 * (t + log(nE * L)))
    s_tp = sHs if adv else sqrt(v_s) * tp
    if adv:
        eks = beta2 * dnum * N * QtP * vsU / 2 + vsD * (sqrt(N) / 2 + (N / 2) * s_tp)
    else:
        eks = (sqrt(v_rk) * dnum * N * QtP * vsU / 2 * tp + me_k * dnum * N ** 1.5 * QtP * vsU / 2
               + vsD * (sqrt(N) / 2 + (N / 2) * s_tp))
    if variant == 'C':
        eks = eks / cp.q2
    T['T8'] = N / (2 * cp.q1) * (nE * sqrt(N / 2) * (cp.q1 / cp.Omega_u) * (T['T1'] + T['T2'])
                                 + nE * (N / 2) * eks)
    return T


def B_tot(cp, stage, joint, variant='A', **kw):
    return float(sum(bounds(cp, stage, joint, variant, **kw).values()))


@contextmanager
def patched_btot(**kw):
    """Make vfr.btot.B_tot (hence dp.calibrate) use bounds(..., **kw) inside the block."""
    orig = bt.B_tot
    bt.B_tot = lambda cp, stage, joint, variant='A': B_tot(cp, stage, joint, variant, **kw)
    try:
        yield
    finally:
        bt.B_tot = orig


# ------------------------------------------------------------------------------------------------ evaluation setting
def evaluation_agreement(setting: str | None = None, n_bar_O: int = 10 ** 6):
    """The cost-benchmark agreement of bench/bench_micro.py (d_R = 4, d_O = 6, n_R^max = 2000, bounds of the
    synthetic population), optionally with a paper setting ('I', 'P')."""
    from vfr import dp
    kw = dp.setting(setting) if setting else {}
    return dp.Agreement(n_R_max=2000, n_bar_O=n_bar_O, d_R=4, d_O=6, B_R=5.59, B_O=6.24, B_y=2.89, **kw)


def calibrate(ag, model: str = 'single', **kw):
    """dp.calibrate at the repo's CKKS parameters with B_tot from `model`."""
    from vfr import common as C
    from vfr import dp
    ck = C.make_ckks(C.CKKSParams())
    qs = list(ck.qs)
    with patched_btot(model=model, **kw):
        return dp.calibrate(ag, ck.N, qs[2], qs[3], qs[0] * qs[1], C.gadget_constants(ck))


def example_circuit(ag=None) -> CircuitParams:
    """The CircuitParams of the calibrated evaluation setting (Omega_V from Calibrate)."""
    from vfr import common as C
    from vfr import dp
    ag = ag or evaluation_agreement()
    ck = C.make_ckks(C.CKKSParams())
    qs = list(ck.qs)
    cal = dp.calibrate(ag, ck.N, qs[2], qs[3], qs[0] * qs[1], C.gadget_constants(ck))
    g = C.gadget_constants(ck)
    return CircuitParams(N=ck.N, n_bar=ag.n_bar_O, d_R=ag.d_R, d_O=ag.d_O, B_R=ag.B_R, B_O=ag.B_O, B_y=ag.B_y,
                         q1=qs[2], q2=qs[3], Omega_U=float(cal['Omega_U']), Omega_V=cal['Omega_V'],
                         Omega_u=float(cal['Omega_u']), delta_B=ag.delta_B, **g)
