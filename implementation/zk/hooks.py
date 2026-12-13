"""Optional protocol hooks: R proves its key material well formed, O verifies before using any of it.

Used by vfr/party_r.py and vfr/party_o.py when both parties run with opts['zk_keys'] = True, right after R's key
message.  In the current (threshold) flow R's key message is its share p0_R = -a s_R + e, rotkey_b_R (one CKKSCore
share), which has exactly the single-key format, so the same proof shows that R's shares are short ("key generation
with R committing first, plus proofs that its shares are short", spec Section ext); in the single-key design it is
R's whole key set.  The a's are always expanded by O from its own seed `crs`.

Wire: R -> O 'zk_keys' (statement digest, for the transcript), then the proof's own traffic on the same socket
(not framed by wire.Channel; its byte counts are returned), then O -> R 'zk_keys_verdict'.  On rejection O sends
'refuse' instead and aborts the run: no key of R's is used, no release happens.
"""
from __future__ import annotations

import numpy as np

from . import keys_zk as K
from . import vfr_adapter as VA


def r_prove_keys(ch, ck, cp, crs: bytes, sR, p0R, bR, params: K.ZKParams | None = None, strict: bool = True) -> dict:
    """R's side.  Returns the proof statistics; stats['accepted'] is O's verdict (False: O refuses the run).
    With strict=True (always, outside tests) R first checks its own witness and raises ValueError, before sending
    anything, if its keys miss the bounds (it then regenerates them)."""
    params = params or K.ZKParams()
    keys = VA.publics_from_vfr(ck, crs, p0R, bR, VA.coeff_context(ck, cp))
    s = np.asarray(ck._test_secret_coeffs(sR), dtype=np.int8)
    e, _ = K.recover_errors(keys, s, params)
    st = K.build_statement(params, keys)
    if strict and not K.witness_ok(params, st, s, e):
        raise ValueError("R's keys do not meet the key proof's bounds; regenerate them")
    ch.send('zk_keys', meta=dict(digest=st.digest().hex(), zk=params.as_dict()))
    res = K.prove_keys(params, s, e, st, ch.sock, strict=strict)
    mtype, meta, _ = ch.recv()
    res['verdict_msg'] = mtype
    if mtype != 'zk_keys_verdict' or not meta.get('accepted'):
        res['accepted'] = False
        res['reason'] = meta.get('reason', mtype)
    return res


def o_verify_keys(ch, ck, cp, crs: bytes, p0R, bR, params: K.ZKParams | None = None):
    """O's side.  Returns (accepted, stats).  On False the caller must abort (it has already been told to)."""
    params = params or K.ZKParams()
    keys = VA.publics_from_vfr(ck, crs, p0R, bR, VA.coeff_context(ck, cp))
    st = K.build_statement(params, keys)
    ch.recv('zk_keys')        # (the proof itself compares the statement digests)
    ok, stats = K.verify_keys(params, st, ch.sock, return_stats=True)
    if ok:
        ch.send('zk_keys_verdict', meta=dict(accepted=True))
    else:
        ch.send('refuse', meta=dict(reason='key proof rejected: ' + str(stats.get('reason', stats.get('error', '')))))
    return ok, stats
