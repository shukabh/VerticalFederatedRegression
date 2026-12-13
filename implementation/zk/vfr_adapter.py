"""Adapter from the protocol's native layer (vfr_native.CKKSCore) to the key proof's statement.

R's single-key keys as CKKSCore computes them: pk_gen(s, seed) is
b = -a s + e with a = PRG(seed, "pk-a") over Q, and rotkey_gen(s, seed) is, for each EvalSum index idx and digit j,
b_j = -a_j sigma_{idx^-1}(s) + e_j + [i in digit j] (P mod q_i) s over QP with a_j = PRG(crs, "rk-a|idx|j"), all in
EVALUATION form.  O never takes an `a` from R: it expands them from the joint key seed (vfr.common.key_seed: O's seed in the public
parameters hashed with R's), passed here as `crs` (prg_poly below is a
transcription of CKKSCore::prg_poly, checked against it by the tests) and converts everything to COEFFICIENT form.

    keys = publics_from_vfr(ck, crs, p0, rotkey_b)                 # both parties (O: from R's message and its crs)
    s, errors = witness_from_vfr(ck, sR, keys)                      # R only
"""
from __future__ import annotations

import hashlib

import numpy as np

from . import keys_zk as K


def prg_poly(seed: bytes, label: str, moduli, N: int) -> np.ndarray:
    """CKKSCore::prg_poly: uniform residues written directly in EVALUATION form, SHAKE-256 with rejection sampling."""
    out = np.empty((len(moduli), N), dtype=np.uint64)
    for i, q in enumerate(moduli):
        q = int(q)
        bits = q.bit_length()
        mask = (1 << bits) - 1
        head = f'VFR31-PRG|{label}|{i}|{q}|'.encode() + bytes(seed)
        need = N * 8 * 3
        while True:
            buf = np.frombuffer(hashlib.shake_256(head).digest(need), dtype='<u8') & np.uint64(mask)
            acc = buf[buf < np.uint64(q)]
            if len(acc) >= N:
                out[i] = acc[:N]
                break
            need *= 2
    return out


def coeff_context(ck, ckks_params=None):
    """zk_native.OfheCtx with the same parameters as CKKSCore `ck` (EVALUATION -> COEFFICIENT conversions)."""
    from vfr.common import CKKSParams
    ctx = K.ofhe_context(ckks_params or CKKSParams())
    if list(ctx.qs) != list(ck.qs) or list(ctx.ps) != list(ck.ps):
        raise ValueError('OfheCtx and CKKSCore have different moduli: pass the CKKSParams used for ck')
    return ctx


def publics_from_vfr(ck, crs: bytes, p0, rotkey_b, ctx=None, indices=None):
    """Key dicts (COEFFICIENT form) of R's single-key pk and rotation keys as CKKSCore lays them out.
    p0: (nQ, N) EVALUATION; rotkey_b: (n_idx, dnum, nQ + nP, N) EVALUATION; a's expanded from O's seed crs."""
    ctx = ctx or coeff_context(ck)
    N, qs, ps = ck.N, list(ck.qs), list(ck.ps)
    idx = list(indices if indices is not None else ck.automorphism_indices())
    keys = [K.key_dict('pk', qs, ctx.to_coeff(prg_poly(crs, 'pk-a', qs, N), False),
                       ctx.to_coeff(np.ascontiguousarray(p0, dtype=np.uint64), False), 1)]
    rk = np.asarray(rotkey_b)
    if rk.shape[0] != len(idx):
        raise ValueError('rotkey_b does not match the index list')
    for ii, g in enumerate(idx):
        for j in range(rk.shape[1]):
            a = ctx.to_coeff(prg_poly(crs, f'rk-a|{g}|{j}', qs + ps, N), True)
            b = ctx.to_coeff(np.ascontiguousarray(rk[ii, j], dtype=np.uint64), True)
            keys.append(K.key_dict(f'rk{g}_d{j}', qs + ps, a, b, K.auto_inverse(g, N), K.rotation_gadget(ctx, j)))
    return keys


def witness_from_vfr(ck, sR, keys, params: K.ZKParams | None = None):
    """R's witness: its ternary secret (coefficients) and the errors implied by its keys."""
    s = np.asarray(ck._test_secret_coeffs(sR), dtype=np.int8)
    e, cons = K.recover_errors(keys, s, params)
    if not all(cons):
        raise ValueError('keys are not consistent with one integer error per key')
    return s, e
