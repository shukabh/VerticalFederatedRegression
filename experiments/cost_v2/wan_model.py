"""Trace-driven WAN model: replays a measured run's message trace over a link of given rate and RTT.

Input: one run record of ccommon.one_run (events_R, events_O: for every framed message the time each party called
and returned from send/recv, and its bytes; the key proof as one block per party), measured on any transport.
Each party is replayed as a sequence of local compute segments (the measured gaps between its message calls) and
message events:
  send   the message enters the link in that direction at the sender's replayed time; it is serialized after the
         previous message of that direction (FIFO, rate r) and arrives RTT/2 after its last bit; the sender then
         continues after its measured busy part of the send (encoding; time spent blocked because the peer was not yet
         reading is not counted);
  recv   the receiver continues at max(its replayed call time, arrival) plus the measured processing after both sides
         were ready (decoding and the local copy);
  zk     the key proof (interactive; its rounds are not framed): both parties leave it at the later of (replayed
         start + measured duration) over the two parties, plus its traffic at rate r plus zk_rounds x RTT (zk_rounds
         is a parameter, estimated from the emulated runs, see report).
Compute is taken as measured, so the model assumes the compute does not change with the network.  Output: the replayed
end-to-end time and each party's replayed busy/idle time.  With r = inf and RTT = 0 the replay reproduces the measured
run (the check `replay_identity`).
"""
from __future__ import annotations

import math


def _norm_events(events, zk_role):
    """Split a party's event list into replay items, folding the framed messages inside the zk block into it."""
    zk = [e for e in events if e['ev'] == 'zk']
    blocks = [(e['t_call'], e['t_done']) for e in zk]
    out = []
    for e in events:
        if e['ev'] == 'zk':
            out.append(dict(kind='zk', t_call=e['t_call'], t_done=e['t_done'],
                            bytes=int(e.get('stats', {}).get('bytes_sent', 0)) + int(e.get('stats', {}).get('bytes_recv', 0))))
            continue
        if any(a <= e['t_call'] <= b for a, b in blocks):
            continue
        out.append(dict(kind=e['ev'], type=e['type'], t_call=e['t_call'], t_done=e['t_done'], bytes=int(e['bytes'])))
    out.sort(key=lambda x: x['t_call'])
    return out


def prepare(rec):
    """Per-party item lists with gaps and busy times, and the message pairing."""
    P = {}
    for role in ('R', 'O'):
        ev = _norm_events(rec[f'events_{role}'], 'prover' if role == 'R' else 'verifier')
        t_start = rec['t0'][role]
        P[role] = dict(items=ev, t_start=t_start)
    # pair messages per direction in order
    for src, dst in (('R', 'O'), ('O', 'R')):
        sends = [it for it in P[src]['items'] if it['kind'] == 'send']
        recvs = [it for it in P[dst]['items'] if it['kind'] == 'recv']
        if len(sends) != len(recvs):
            raise ValueError(f'{src}->{dst}: {len(sends)} sends vs {len(recvs)} recvs')
        for k, (s, r) in enumerate(zip(sends, recvs)):
            if s['type'] != r['type']:
                raise ValueError(f'message order mismatch {s["type"]} vs {r["type"]}')
            s['key'] = r['key'] = (src, k)
            # busy part of the send: from the later of (send call, peer's recv call) to the send's return
            s['busy'] = max(0.0, s['t_done'] - max(s['t_call'], r['t_call'])) if r['t_call'] > s['t_call'] else \
                s['t_done'] - s['t_call']
            # receiver's processing after both were ready
            r['proc'] = max(0.0, r['t_done'] - max(r['t_call'], s['t_call']))
    for role in ('R', 'O'):
        prev = P[role]['t_start']
        for it in P[role]['items']:
            it['gap'] = max(0.0, it['t_call'] - prev)
            prev = it['t_done']
        P[role]['t_end'] = rec['t0'][role] + rec['party_wall'][role]
        P[role]['tail'] = max(0.0, P[role]['t_end'] - prev)
    return P


def replay(rec, rate_mbit=math.inf, rtt_ms=0.0, zk_rounds=0, P=None):
    P = P or prepare(rec)
    bps = rate_mbit * 1e6
    owd = rtt_ms / 2000.0
    t0 = min(P['R']['t_start'], P['O']['t_start'])
    clock = {r: P[r]['t_start'] - t0 for r in ('R', 'O')}
    idx = {'R': 0, 'O': 0}
    link_free = {'R': 0.0, 'O': 0.0}          # by source party
    arrival = {}
    zk_ready = {}
    waited = {'R': 0.0, 'O': 0.0}
    n = {r: len(P[r]['items']) for r in ('R', 'O')}
    stuck = 0
    while idx['R'] < n['R'] or idx['O'] < n['O']:
        progressed = False
        for role in ('R', 'O'):
            if idx[role] >= n[role]:
                continue
            it = P[role]['items'][idx[role]]
            if it['kind'] == 'send':
                clock[role] += it['gap']
                start = max(clock[role], link_free[role])
                fin = start + (8.0 * it['bytes'] / bps if math.isfinite(bps) else 0.0)
                link_free[role] = fin
                arrival[it['key']] = fin + owd
                clock[role] += it['busy']
                idx[role] += 1
                progressed = True
            elif it['kind'] == 'recv':
                if it['key'] not in arrival:
                    continue
                ready = clock[role] + it['gap']
                t = max(ready, arrival[it['key']])
                waited[role] += t - ready
                clock[role] = t + it['proc']
                idx[role] += 1
                progressed = True
            else:                                  # zk block: both parties must reach it
                if role not in zk_ready:
                    zk_ready[role] = clock[role] + it['gap']
                other = 'O' if role == 'R' else 'R'
                if other not in zk_ready:
                    continue
                # interactive: both parties leave the proof together, at the later of their measured ends (each
                # party's replayed start + its measured duration), delayed by the proof's traffic and rounds
                end = max(zk_ready[r] + P[r]['items'][idx[r]]['t_done'] - P[r]['items'][idx[r]]['t_call']
                          for r in ('R', 'O'))
                b = max(P[r]['items'][idx[r]]['bytes'] for r in ('R', 'O'))
                end += (8.0 * b / bps if math.isfinite(bps) else 0.0) + zk_rounds * 2 * owd
                for r in ('R', 'O'):
                    clock[r] = end
                    idx[r] += 1
                zk_ready.clear()
                progressed = True
                break
        if not progressed:
            stuck += 1
            if stuck > 3:
                raise RuntimeError('replay deadlock')
        else:
            stuck = 0
    end = {r: clock[r] + P[r]['tail'] for r in ('R', 'O')}
    return dict(wall=max(end.values()), end=end, waited=waited, rate_mbit=rate_mbit, rtt_ms=rtt_ms,
                zk_rounds=zk_rounds)


def replay_identity(rec):
    """Consistency check only (not a validation of the model): the replay at infinite rate and zero RTT against the
    measured party walls of the same run.  The model is validated against the emulated WAN runs; zk_rounds is fitted
    from the emulated runs with the key proof (the emp-ot setup alone is a few hundred round trips)."""
    r = replay(rec)
    meas = max(rec['t0'][x] + rec['party_wall'][x] for x in ('R', 'O')) - min(rec['t0'].values())
    return dict(replayed=r['wall'], measured=meas, ratio=r['wall'] / meas)


def simple_bound(rec, rate_mbit, rtt_ms):
    """The naive model: LAN wall + all bytes / rate + rounds x RTT/2 (an upper-bound-like estimate that ignores
    overlap of transfers with the other party's compute)."""
    b = rec.get('comm_bytes_incl_zk', rec['comm_bytes'])
    return rec['wall'] + 8.0 * b / (rate_mbit * 1e6) + rec['rounds_framed'] * rtt_ms / 2000.0


def fit_zk_rounds(pairs, grid=range(0, 1001)):
    """zk_rounds that minimizes the squared relative error of the replayed end-to-end time over pairs
    (lan_record, emulated_record) with the key proof on; returns (best, [(rounds, rel. errors)]) on the grid."""
    best, curve = None, []
    for z in grid:
        errs = []
        for lan, emu in pairs:
            meas = max(emu['t0'][x] + emu['party_wall'][x] for x in ('R', 'O')) - min(emu['t0'].values())
            pred = replay(lan, emu['wan']['rate_mbit'], emu['wan']['rtt_ms'], zk_rounds=z)['wall']
            errs.append(pred / meas - 1)
        sse = sum(e * e for e in errs)
        curve.append((z, errs))
        if best is None or sse < best[1]:
            best = (z, sse)
    return best[0], curve
