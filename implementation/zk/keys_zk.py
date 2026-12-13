"""Zero-knowledge proof, by R to O, that R's single-key CKKS key material is well formed.

Statement (public): N; for every key k (the public key and one key per rotation index and digit) its moduli
q_{k,i}, polynomials a_k, b_k (COEFFICIENT-form residues, shape (towers, N)), automorphism index t_k and gadget
constants g_{k,i}; the bounds of `ZKParams`.  Witness (R's): the ternary secret s and the integer error polynomials
e_k.  Relation, for every key and every tower, with ONE integer s and ONE integer e_k across all towers:

    b_k = -a_k * sigma_{t_k}(s) + e_k + g_{k,i} s   (mod q_{k,i}),   s in {-1,0,1}^N,  ||e_k||_inf <= B_e,
    and (optional) ||e_k||_2^2 <= B2e, ||s||_2^2 <= Hs.

OpenFHE 1.5.1's formats: the public key is (b, a) over Q with t = 1, g = 0; the rotation key of automorphism index
idx (X -> X^idx) has, for each digit j, b_j = -a_j sigma_{idx^-1}(s) + e_j + [i in digit j] (P mod q_i) s over QP
(KeySwitchHYBRID::KeySwitchGenInternal with oldKey = s, newKey = sigma_{idx^-1}(s)).  `zk_native.OfheCtx` generates
such keys with the library's own KeyGen / EvalAutomorphismKeyGen and returns them in this format; `key_from_eval`
converts EVALUATION-form arrays (as the protocol code holds them) to it.

Proof system: VOLE-based designated-verifier ZK over F_p, p = 2^61 - 1 (emp-ot's malicious F_p sVOLE for the
correlations; the checks are ours, implementation/zk/native/zk_proto.cpp, see DESIGN.md):
  * commitments to the base-3 digit of s and to a mixed-radix decomposition of e + B_e (exact range);
  * one random linear combination per prime q (verifier's coins, after the commitments) reduces all key relations
    modulo q to one integer equation  <c, w> - t = k q, proved in F_p with 30-bit limbs, a committed quotient k and
    carry c (bit-decomposed), all without wraparound in F_p;
  * one batched QuickSilver polynomial check of degree D = max radix for every range constraint and the l2 norms.

Python API (R is the prover, O the verifier; both run at the same message boundary on the same socket):
    prove_keys(params, s, errors, publics, sock)            -> stats dict (stats['accepted'] is O's verdict)
    verify_keys(params, publics, sock)                       -> bool
    run_local(params, publics, s, errors)                    -> (prover_stats, verifier_stats), over a socketpair
By default each side runs in a forked child (emp aborts the process on a protocol error; a crash or a timeout is then a
rejection, not a crash of the party).
"""
from __future__ import annotations

import json
import math
import os
import select
import signal
import socket
import time
from dataclasses import dataclass, field

import numpy as np

from . import zk_native as zn

SIGMA_E = 3.2          # error s.d. bound of the error analysis (OpenFHE uses 3.19)
B_E_OPENFHE = 27       # OpenFHE 1.5.1's table sampler at sigma = 3.19 never returns |e| > 27 (crypto proofs, 05b)


def default_digits(B_e: int):
    """Mixed-radix digits (radix, weight) with sum_d weight_d (radix_d - 1) = 2 B_e exactly (soundness) and a greedy
    decomposition of every value in [0, 2 B_e] (completeness).  Prefers a factorization 2 B_e + 1 = r1 r2 (two
    digits, cost r1^2 + r2^2 at the prover), else a single digit when 2 B_e + 1 <= 16, else weighted binary."""
    R = 2 * B_e + 1
    if R <= 16:
        return [(R, 1)]
    best = None
    for r1 in range(2, 65):
        if R % r1 == 0 and 2 <= R // r1 <= 64:
            r2 = R // r1
            c = r1 * r1 + r2 * r2
            if best is None or c < best[0]:
                best = (c, max(r1, r2), min(r1, r2))
    if best is not None:
        _, hi, lo = best
        return [(hi, 1), (lo, hi)]
    k = max(1, (2 * B_e).bit_length())
    ws = [1 << i for i in range(k - 1)]
    last = 2 * B_e - (sum(ws))
    if last <= 0:
        return [(2, w) for w in ws if w <= 2 * B_e]
    return [(2, w) for w in ws] + [(2, last)]


@dataclass
class ZKParams:
    """Public parameters of the key proof (both parties must use the same)."""
    B_e: int = B_E_OPENFHE           # l_inf bound of every key error
    l2_factor: float | None = 1.25   # B2e = floor(l2_factor * N * sigma_e^2); None: no l2 proof of the errors
    sigma_e: float = SIGMA_E
    hw_factor: float | None = 0.70   # Hs = ceil(hw_factor * N) bounds ||s||_2^2 = HW(s); None: not proved
    digits: list | None = None       # None: default_digits(B_e)
    W: int = 30                      # limb width of the integer reduction modulo q
    threads: int = 0                 # 0: all cores
    timeout: float = 1800.0          # seconds, for the isolated (forked) runs

    def B2e(self, N: int) -> int:
        return 0 if self.l2_factor is None else int(math.floor(self.l2_factor * N * self.sigma_e ** 2))

    def Hs(self, N: int) -> int:
        return 0 if self.hw_factor is None else int(math.ceil(self.hw_factor * N))

    def digit_list(self):
        return [tuple(d) for d in (self.digits or default_digits(self.B_e))]

    def as_dict(self):
        return dict(B_e=self.B_e, l2_factor=self.l2_factor, sigma_e=self.sigma_e, hw_factor=self.hw_factor,
                    digits=self.digit_list(), W=self.W)


# ------------------------------------------------------------------------------------------------ statements
def key_dict(name, moduli, a, b, auto_t=1, gadget=None) -> dict:
    """One key relation b = -a sigma_t(s) + e + g s (mod each modulus); a, b of shape (towers, N), COEFFICIENT form."""
    a = np.ascontiguousarray(a, dtype=np.uint64)
    b = np.ascontiguousarray(b, dtype=np.uint64)
    moduli = [int(q) for q in moduli]
    if a.shape != b.shape or a.shape[0] != len(moduli):
        raise ValueError(f'key {name}: a, b must have shape (towers, N) with one row per modulus')
    return dict(name=str(name), moduli=moduli, a=a, b=b, auto_t=int(auto_t),
                gadget=[int(g) for g in (gadget if gadget is not None else [0] * len(moduli))])


def build_statement(params: ZKParams, publics) -> 'zn.Statement':
    """publics: a zk_native.Statement (returned unchanged) or a list of key dicts (see key_dict)."""
    if isinstance(publics, zn.Statement):
        return publics
    keys = list(publics)
    if not keys:
        raise ValueError('empty key set')
    N = int(np.asarray(keys[0]['a']).shape[1])
    return zn.Statement(N, keys, int(params.B_e), params.digit_list(), params.B2e(N), params.Hs(N), int(params.W),
                        int(params.threads))


def recover_errors(publics_or_statement, s, params: ZKParams | None = None):
    """R's side: e_k = b_k + a_k sigma(s) - g s (centred), and whether each key's towers agree on one integer e_k."""
    st = build_statement(params or ZKParams(), publics_or_statement)
    e, cons = zn.recover_errors(st, np.asarray(s, dtype=np.int8))
    return e, cons


def plain_check(params: ZKParams, publics, s, errors) -> dict:
    """Direct (non-ZK) check of the relation and of the bounds; for tests and for R before proving."""
    st = build_statement(params, publics)
    return zn.plain_check(st, np.asarray(s, dtype=np.int8), np.asarray(errors, dtype=np.int64))


def witness_ok(params: ZKParams, publics, s, errors) -> bool:
    r = plain_check(params, publics, s, errors)
    return all(r['key_ok']) and r['s_ternary'] and r['e_linf_ok'] and r['e_l2_ok'] and r['s_l2_ok']


# ------------------------------------------------------------------------------------------------ isolation
def _run_isolated(fn, timeout: float):
    """Run fn() in a forked child; return its JSON-able result, or a rejection if it dies or times out."""
    r, w = os.pipe()
    pid = os.fork()
    if pid == 0:                                    # child
        code = 0
        try:
            os.close(r)
            t0 = time.process_time()
            res = fn()
            res['cpu_s'] = time.process_time() - t0
            ru = __import__('resource').getrusage(__import__('resource').RUSAGE_SELF)
            res['peak_rss_kb'] = ru.ru_maxrss
        except BaseException as ex:                 # noqa: BLE001 -- report everything to the parent
            res = dict(accepted=False, error=f'{type(ex).__name__}: {ex}')
            code = 3
        try:
            data = json.dumps(res).encode()
            view = memoryview(data)
            while view:
                n = os.write(w, view)
                view = view[n:]
            os.close(w)
        finally:
            os._exit(code)
    os.close(w)
    chunks, deadline = [], time.time() + timeout
    timed_out = False
    while True:
        left = deadline - time.time()
        if left <= 0:
            timed_out = True
            break
        rd, _, _ = select.select([r], [], [], min(left, 1.0))
        if rd:
            b = os.read(r, 1 << 20)
            if not b:
                break
            chunks.append(b)
    os.close(r)
    if timed_out:
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    _, status = os.waitpid(pid, 0)
    if timed_out:
        return dict(accepted=False, reason='timeout', error='proof timed out')
    try:
        res = json.loads(b''.join(chunks).decode()) if chunks else None
    except ValueError:
        res = None
    if res is None:
        return dict(accepted=False, reason='proof process died', error=f'exit status {status}')
    return res


def _fd(sock) -> int:
    return sock if isinstance(sock, int) else sock.fileno()


# ------------------------------------------------------------------------------------------------ API
def prove_keys(params: ZKParams, s, errors, publics, sock, strict: bool = True, isolate: bool = True) -> dict:
    """R's side.  s: (N,) ternary; errors: (K, N) integers in the key order of `publics`.  With strict=True the witness
    is checked first (ValueError, nothing sent, if it does not satisfy the relation and bounds: R must then
    regenerate its keys).  Returns the native statistics; 'accepted' is O's verdict."""
    st = build_statement(params, publics)
    s = np.ascontiguousarray(s, dtype=np.int8)
    errors = np.ascontiguousarray(errors, dtype=np.int64)
    if strict and not witness_ok(params, st, s, errors):
        raise ValueError('the witness does not satisfy the key relation and bounds; regenerate the keys')
    fd = _fd(sock)
    call = lambda: dict(zn.prove(fd, st, s, errors, strict))   # noqa: E731
    return _run_isolated(call, params.timeout) if isolate else call()


def verify_keys(params: ZKParams, publics, sock, isolate: bool = True, return_stats: bool = False):
    """O's side.  True iff the proof is accepted.  O must abort the protocol (and not use any of R's keys) on False.
    O must also have checked that every a_k is the one derived from its own seed (see DESIGN.md, Section 2)."""
    st = build_statement(params, publics)
    fd = _fd(sock)
    call = lambda: dict(zn.verify(fd, st))   # noqa: E731
    res = _run_isolated(call, params.timeout) if isolate else call()
    ok = bool(res.get('accepted', False))
    return (ok, res) if return_stats else ok


def run_local(params: ZKParams, publics, s, errors, strict: bool = False, threads_each: int | None = None):
    """Both sides over a socketpair, each in its own forked process (tests, benchmarks).  Returns (prover, verifier)
    statistics.  strict=False lets a test drive a cheating prover with an arbitrary witness."""
    if threads_each is not None:
        params = ZKParams(**{**params.__dict__, 'threads': threads_each})
    st = build_statement(params, publics)
    s = np.ascontiguousarray(s, dtype=np.int8)
    errors = np.ascontiguousarray(errors, dtype=np.int64)
    a, b = socket.socketpair()
    try:
        pv = {}
        rp, wp = os.pipe()
        pid = os.fork()
        if pid == 0:                                # prover process
            try:
                os.close(rp)
                b.close()
                res = _run_isolated(lambda: dict(zn.prove(a.fileno(), st, s, errors, strict)), params.timeout)
                os.write(wp, json.dumps(res).encode())
            finally:
                os._exit(0)
        os.close(wp)
        a.close()
        ver = _run_isolated(lambda: dict(zn.verify(b.fileno(), st)), params.timeout)
        b.close()
        data = b''
        while True:
            chunk = os.read(rp, 1 << 20)
            if not chunk:
                break
            data += chunk
        os.close(rp)
        os.waitpid(pid, 0)
        pv = json.loads(data.decode()) if data else dict(accepted=False, error='prover process died')
        return pv, ver
    finally:
        for x in (a, b):
            try:
                x.close()
            except OSError:
                pass


# ------------------------------------------------------------------------------------------------ OpenFHE helpers
def ofhe_context(cp=None):
    """zk_native.OfheCtx with the repo's CKKS parameters (vfr.common.CKKSParams) or a dict / CKKSParams `cp`."""
    if cp is None:
        from vfr.common import CKKSParams
        cp = CKKSParams()
    d = cp if isinstance(cp, dict) else cp.as_dict()
    return zn.OfheCtx(d['logN'], d['depth'], d['scaling_mod_size'], d['first_mod_size'], d['dnum'], d['sec128'])


def keygen_single(ctx, indices=None, params: ZKParams | None = None, max_tries: int = 20):
    """Single-key CKKS keys from OpenFHE 1.5.1 (KeyGen + EvalAutomorphismKeyGen, hybrid key switching) for the EvalSum
    indices (default) and R's witness.  Regenerates (honest R's rule) until the witness meets the proof's bounds.
    Returns (keys, s, errors)."""
    params = params or ZKParams()
    idx = list(ctx.evalsum_indices if indices is None else indices)
    for _ in range(max_tries):
        ks = ctx.keygen_single(idx)
        st = build_statement(params, ks['keys'])
        e, cons = zn.recover_errors(st, ks['s'])
        if all(cons) and witness_ok(params, st, ks['s'], e):
            return ks['keys'], ks['s'], e
    raise RuntimeError('could not generate keys within the proof bounds')


def key_from_eval(ctx, name, eval_rows, a_eval_rows, QP: bool, auto_t=1, gadget=None):
    """A key dict from EVALUATION-form residues (shape (towers, N), towers of Q or of QP in OpenFHE's order)."""
    b = ctx.to_coeff(np.ascontiguousarray(eval_rows, dtype=np.uint64), QP)
    a = ctx.to_coeff(np.ascontiguousarray(a_eval_rows, dtype=np.uint64), QP)
    moduli = list(ctx.qs) + (list(ctx.ps) if QP else [])
    return key_dict(name, moduli, a, b, auto_t, gadget)


def rotation_gadget(ctx, digit: int):
    """OpenFHE's hybrid gadget constants of digit j over QP: P mod q_i on the towers of digit j, 0 elsewhere."""
    pm = ctx.pmodq()
    nQ, alpha = len(ctx.qs), ctx.alpha
    g = [0] * (nQ + len(ctx.ps))
    for i in range(alpha * digit, min(nQ, alpha * (digit + 1))):
        g[i] = int(pm[i])
    return g


def auto_inverse(idx: int, N: int) -> int:
    """t = idx^{-1} mod 2N: OpenFHE's rotation key for index idx switches from sigma_{idx^{-1}}(s) to s."""
    return pow(int(idx), -1, 2 * N)


def apply_auto(s, t: int):
    """sigma_t(s) for an integer polynomial s (X -> X^t in Z[X]/(X^N + 1))."""
    s = np.asarray(s, dtype=np.int64)
    pos, neg = zn.auto_map(len(s), int(t))
    out = np.zeros_like(s)
    out[np.asarray(pos)] = np.where(np.asarray(neg, dtype=bool), -s, s)
    return out


def keys_from_witness(keys, s, errors):
    """Recompute every b_k = -a_k sigma_{t_k}(s) + e_k + g_k s (mod each tower) for given integer s, e_k and the public
    a_k, t_k, g_k of `keys` (tests: build malformed keys with an arbitrary, e.g. non-ternary, witness)."""
    s = np.asarray(s, dtype=np.int64)
    out = []
    for k, kd in enumerate(keys):
        ss = apply_auto(s, kd['auto_t'])
        e = np.asarray(errors[k], dtype=np.int64)
        b = np.empty_like(kd['a'])
        for i, q in enumerate(kd['moduli']):
            prod = np.asarray(zn.negacyclic_mul(kd['a'][i], np.mod(ss, q).astype(np.uint64), q), dtype=object)
            row = (-prod + np.mod(e, q).astype(object) + int(kd['gadget'][i]) * np.mod(s, q).astype(object)) % q
            b[i] = row.astype(np.uint64)
        out.append(key_dict(kd['name'], kd['moduli'], kd['a'], b, kd['auto_t'], kd['gadget']))
    return out
