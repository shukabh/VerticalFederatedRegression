"""Shared pieces of the cost-scaling study of the single-key v3.1 protocol (reports/cost_v2/).

What is measured per run (production path: vfr.party_r.run_R and vfr.party_o.run_O in two spawned OS processes,
exact discrete-Gaussian noise, single-run ledger in a fresh file, 4 OpenMP threads per party, 4 parallel entries):
  * wall time per party per phase (the parties' own timers, `timings`, and their phase marks: wall, process CPU over
    all threads, peak RSS), and the derived phases of experiments/large/lcommon.measured_phases_from (the phases of
    the old cost table, so old and new rows are comparable);
  * every message: type, direction, bytes, number of binary fields (ciphertext counts are derived from the field
    names), and the time each party called and returned from send/recv (recorded by wrapping vfr.wire.Channel in the
    spawned processes; nothing in vfr/ is modified).  These timestamps drive the trace-driven WAN model (wan_model.py);
  * the key proof's own traffic (it bypasses wire.Channel): bytes and times from the zk hooks' statistics, captured by
    wrapping zk.hooks in the spawned processes;
  * machine state: 1-min load average right before the run (after waiting until it is <= LOAD_MAX, up to
    COOLDOWN_MAX s) and right after, and the 'external load' during the run: busy CPU-seconds of the whole machine
    (/proc/stat, incl. steal) minus the CPU-seconds of this harness and both parties (and their children), divided by
    the wall time.  A run is flagged `contended` if either the load before or the external load exceeds LOAD_MAX;
    run_sweep.py re-runs flagged points.

Transport: 'socketpair' (AF_UNIX, as vfr.protocol.run: the LAN numbers), 'tcp' (one TCP connection over loopback,
TCP_NODELAY) or 'wan' (two loopback TCP connections joined by the userspace link emulator of shaper.py: one-way delay
RTT/2 and a rate limit per direction).  tc netem is not available in this container (the kernel has no sch_netem),
so WAN conditions are emulated in user space; see shaper.py.
"""
from __future__ import annotations

import json
import math
import multiprocessing as mp
import os
import queue as _queue
import socket
import subprocess
import sys
import tempfile
import time
import traceback

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, '..', '..'))
for _p in (HERE, os.path.join(ROOT, 'experiments', 'large'), os.path.join(ROOT, 'implementation'),
           os.path.join(ROOT, 'implementation', 'bench')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

REPORT = os.path.join(ROOT, 'reports', 'cost_v2')
RAW = os.path.join(REPORT, 'raw')
WORK = os.path.join(ROOT, 'experiments', '_work', 'cost_v2')
THREADS = 4
SLOTS = 8192
DELTA = 1e-9
LOAD_MAX = 1.5
COOLDOWN_MAX = 900.0
MB = 2 ** 20


def n_bar(n_scope):
    return int(math.ceil(n_scope / SLOTS) * SLOTS)


def git_head():
    try:
        return subprocess.check_output(['git', '-C', ROOT, 'rev-parse', 'HEAD'], text=True).strip()
    except Exception:  # noqa: BLE001
        return None


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        o = float(o)
    if isinstance(o, float) and not math.isfinite(o):
        return None if math.isnan(o) else ('inf' if o > 0 else '-inf')
    if isinstance(o, (bytes, bytearray)):
        return o.hex()
    return o


# ------------------------------------------------------------------------------------------- machine state
def proc_stat_busy():
    """Busy CPU seconds of the whole machine since boot (user+nice+system+irq+softirq+steal), from /proc/stat."""
    with open('/proc/stat') as fh:
        f = fh.readline().split()
    v = [int(x) for x in f[1:]]
    user, nice, system, idle, iowait, irq, softirq, steal = (v + [0] * 8)[:8]
    return (user + nice + system + irq + softirq + steal) / os.sysconf('SC_CLK_TCK')


def self_cpu():
    """CPU seconds of this process and its waited-for children (the party processes, the shaper)."""
    import resource
    a, b = resource.getrusage(resource.RUSAGE_SELF), resource.getrusage(resource.RUSAGE_CHILDREN)
    return a.ru_utime + a.ru_stime + b.ru_utime + b.ru_stime


def meminfo():
    mem = {}
    with open('/proc/meminfo') as fh:
        for line in fh:
            k, v = line.split(':', 1)
            mem[k] = int(v.split()[0])
    return dict(mem_available_GB=mem['MemAvailable'] / 2 ** 20, mem_total_GB=mem['MemTotal'] / 2 ** 20)


def cooldown(load_max=LOAD_MAX, wait_max=COOLDOWN_MAX, poll=5.0):
    """Wait until the 1-min load average is <= load_max (at most wait_max s).  Returns (load, seconds waited)."""
    t0 = time.time()
    while True:
        la = os.getloadavg()[0]
        if la <= load_max or time.time() - t0 >= wait_max:
            return la, time.time() - t0
        time.sleep(poll)


# ------------------------------------------------------------------------------------------- data
def synthetic_paper(n_scope, n_cohort, n, seed):
    """The paper's cost configuration: simulation population, d_R = 4, d_O = 6, 'std' preprocessing (as the old cost
    runs, experiments/large/lcommon.synthetic)."""
    import lcommon as lc
    return lc.synthetic(n_scope, n_cohort, n, seed, 'std')


def synthetic_dims(n_scope, n_cohort, n, d_R, d_O, seed, B_y=3.0):
    """Synthetic data of arbitrary dimension for the p sweep: features N(0, Toeplitz(0.5)) in d_R + d_O dimensions,
    each party's block scaled to unit norm (block normalization, so B_R^2 = 2 with the intercept and B_O = 1 for every
    d), y = standardized linear signal (R^2 = 0.5) clipped at B_y.  The cost does not depend on the values; the bounds
    only enter Calibrate.  Same id scheme and match structure as lcommon.synthetic."""
    from vfr import data
    rng = np.random.default_rng(seed)
    d = d_R + d_O
    taken = set()
    ids_m = data._ids(rng, n, taken)
    ids_O_only = data._ids(rng, n_scope - n, taken)
    ids_R_only = data._ids(rng, n_cohort - n, taken)
    rows = n_scope + n_cohort - n
    # AR(1) features with correlation 0.5 between neighbours (Toeplitz 0.5^|i-j|), generated column by column
    X = np.empty((rows, d))
    X[:, 0] = rng.standard_normal(rows)
    for j in range(1, d):
        X[:, j] = 0.5 * X[:, j - 1] + math.sqrt(0.75) * rng.standard_normal(rows)
    beta = rng.standard_normal(d) / math.sqrt(d)
    sig = X[:n_scope] @ beta
    y = (sig / sig.std() + rng.standard_normal(n_scope)) / math.sqrt(2.0)
    y = np.clip(y, -B_y, B_y)

    def unit(Z):
        nr = np.linalg.norm(Z, axis=1, keepdims=True)
        return Z / np.where(nr > 0, nr, 1.0)
    zR, zO = unit(X[:, :d_R]), unit(X[:, d_R:])
    XR = np.vstack([zR[:n], zR[n_scope:]])
    XO = zO[:n_scope]
    pR, pO = rng.permutation(n_cohort), rng.permutation(n_scope)
    ids_R = ids_m + ids_R_only
    ids_O = ids_m + ids_O_only
    data_R = dict(ids=[ids_R[i] for i in pR], X=XR[pR])
    data_O = dict(ids=[ids_O[i] for i in pO], X=XO[pO], y=y[pO])
    return data_R, data_O, dict(matched=set(ids_m)), dict(B_R=math.sqrt(2.0), B_O=1.0, B_y=float(B_y))


def agreement(cfg, b):
    from vfr import dp
    d_R, d_O = (4, 6) if cfg['data'] == 'paper' else (cfg['d_R'], cfg['d_O'])
    return dp.Agreement(n_R_max=cfg['n_R_max'], n_bar_O=n_bar(cfg['n_scope']), d_R=d_R, d_O=d_O,
                        eps_run=cfg.get('eps', 1.0), delta_run=DELTA, kappa='auto',
                        key_proof=bool(cfg.get('key_proof', False)), **b, **dp.setting(cfg.get('setting', 'I')))


def build(cfg):
    """Data and agreement of a configuration (see run_sweep.configs for the fields).  Publication is benchmarked
    on R's output after the run (publish_cost), so the agreement itself never has publish=True."""
    ns = cfg['n_scope']
    if cfg['data'] == 'paper':
        dR_, dO_, truth, b = synthetic_paper(ns, cfg['n_cohort'], cfg['n'], cfg['seed'])
    else:
        dR_, dO_, truth, b = synthetic_dims(ns, cfg['n_cohort'], cfg['n'], cfg['d_R'], cfg['d_O'], cfg['seed'])
    return dict(data_R=dR_, data_O=dO_, truth=truth, bounds=b, ag=agreement(cfg, b))


# ------------------------------------------------------------------------------------------- party processes
def _instrument(role, rec):
    """Wrap wire.Channel.send/recv (call and return times, type, bytes, field names summary) and the zk hooks
    (full proof statistics) in this party process.  Pure observation: arguments and results pass through."""
    from vfr import wire
    o_send, o_recv = wire.Channel.send, wire.Channel.recv

    def send(self, mtype, meta=None, blobs=None):
        t0 = time.time()
        r = o_send(self, mtype, meta, blobs)
        t1 = time.time()
        last = self.tr.records[-1]
        rec.append(dict(ev='send', type=mtype, t_call=t0, t_done=t1, bytes=last['bytes'],
                        fields=_field_summary(last['fields'])))
        return r

    def recv(self, expect=None):
        t0 = time.time()
        r = o_recv(self, expect)
        t1 = time.time()
        last = self.tr.records[-1]
        rec.append(dict(ev='recv', type=last['type'], t_call=t0, t_done=t1, bytes=last['bytes'],
                        fields=_field_summary(last['fields'])))
        return r
    wire.Channel.send, wire.Channel.recv = send, recv
    try:
        from zk import hooks as ZH
    except Exception:  # noqa: BLE001
        return
    o_prove, o_verify = ZH.r_prove_keys, ZH.o_verify_keys

    def prove(*a, **k):
        t0 = time.time()
        res = o_prove(*a, **k)
        rec.append(dict(ev='zk', role='prover', t_call=t0, t_done=time.time(),
                        stats={kk: v for kk, v in res.items() if isinstance(v, (int, float, str, bool))}))
        return res

    def verify(*a, **k):
        t0 = time.time()
        ok, st = o_verify(*a, **k)
        rec.append(dict(ev='zk', role='verifier', t_call=t0, t_done=time.time(),
                        stats={kk: v for kk, v in st.items() if isinstance(v, (int, float, str, bool))}))
        return ok, st
    ZH.r_prove_keys, ZH.o_verify_keys = prove, verify


def _field_summary(fields: dict):
    """{group: (count, bytes)} of a message's binary fields.  Groups: 'upload_c0' / 'upload_seed' (c0_v_h, seed_v_h),
    'w' (PSI query ciphertexts w<i>_<f>), 'S' / 'Q' (PSI reply ciphertexts), otherwise the field name itself
    (release c0 / c1, keygen seed_R / p0 / rotkey_b, PSI keys context / pk / rk, OPRF blinded / evaluated)."""
    import re
    out = {}
    for name, ln in fields.items():
        m1 = re.match(r'^(c0|seed)_\d+_\d+$', name)
        m2 = re.match(r'^(w|S|Q)\d+_\d+$', name)
        g = ('upload_' + m1.group(1)) if m1 else (m2.group(1) if m2 else name)
        c = out.setdefault(g, [0, 0])
        c[0] += 1
        c[1] += int(ln)
    return out


def _target(role, sock, args, q):
    try:
        sys.setrecursionlimit(10000)
        opts = args[-1]
        if opts.get('omp_threads'):
            os.environ['OMP_NUM_THREADS'] = str(opts['omp_threads'])
        ev = []
        _instrument(role, ev)
        if role == 'R':
            from vfr.party_r import run_R as fn
        else:
            from vfr.party_o import run_O as fn
        import resource
        t0 = time.time()
        res = fn(sock, *args)
        res['events'] = ev
        res['t_start'] = t0
        res['t_end'] = time.time()
        ch = resource.getrusage(resource.RUSAGE_CHILDREN)
        sf = resource.getrusage(resource.RUSAGE_SELF)
        res['rusage'] = dict(self_maxrss_MB=sf.ru_maxrss / 1024.0, children_maxrss_MB=ch.ru_maxrss / 1024.0,
                             self_cpu=sf.ru_utime + sf.ru_stime, children_cpu=ch.ru_utime + ch.ru_stime)
        res.pop('raw', None)
        q.put((role, 'ok', res))
    except BaseException:  # noqa: BLE001
        q.put((role, 'error', traceback.format_exc()))
    finally:
        try:
            sock.close()
        except Exception:  # noqa: BLE001
            pass


def _tcp_pair():
    ls = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    ls.bind(('127.0.0.1', 0))
    ls.listen(1)
    a = socket.create_connection(ls.getsockname())
    b, _ = ls.accept()
    ls.close()
    for s in (a, b):
        s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    return a, b


def run_parties(ag, data_R, data_O, opts_R, opts_O, transport='socketpair', wan=None, timeout=7200):
    """vfr.protocol.run with a choice of transport and the instrumented targets.  wan = dict(rate_mbit, rtt_ms)."""
    ctx = mp.get_context('spawn')
    shaper_proc = None
    if transport == 'socketpair':
        sR, sO = socket.socketpair()
    elif transport == 'tcp':
        sR, sO = _tcp_pair()
    elif transport == 'wan':
        import shaper
        sR, pa = _tcp_pair()
        pb, sO = _tcp_pair()
        stats_q = ctx.Queue()
        shaper_proc = ctx.Process(target=shaper.serve, args=(pa, pb, float(wan['rate_mbit']), float(wan['rtt_ms']),
                                                             stats_q))
        shaper_proc.start()
        pa.close()
        pb.close()
    else:
        raise ValueError(transport)
    q = ctx.Queue()
    pR = ctx.Process(target=_target, args=('R', sR, (ag, _cp(), data_R, opts_R), q))
    pO = ctx.Process(target=_target, args=('O', sO, (ag, _cp(), data_O, opts_O), q))
    pR.start()
    pO.start()
    sR.close()
    sO.close()
    out, errs = {}, {}
    t_end = time.time() + timeout
    while len(out) + len(errs) < 2 and not errs:
        try:
            role, status, res = q.get(timeout=2.0)
        except _queue.Empty:
            dead = [r for r, p in (('R', pR), ('O', pO)) if not p.is_alive() and r not in out]
            if dead or time.time() > t_end:
                try:
                    role, status, res = q.get(timeout=5.0)
                except _queue.Empty:
                    errs['/'.join(dead) or 'timeout'] = f'process exited without a result (exit codes ' \
                        f'R={pR.exitcode}, O={pO.exitcode})'
                    break
            else:
                continue
        if status == 'ok':
            out[role] = res
        else:
            errs[role] = res
    for p in (pR, pO):
        p.join(timeout=30)
        if p.is_alive():
            p.terminate()
    shaper_stats = None
    if shaper_proc is not None:
        try:
            shaper_stats = stats_q.get(timeout=30)
        except _queue.Empty:
            shaper_stats = None
        shaper_proc.join(timeout=30)
        if shaper_proc.is_alive():
            shaper_proc.terminate()
    if errs:
        raise RuntimeError('party failed:\n' + '\n'.join(f'[{k}] {v}' for k, v in errs.items()))
    return out['R'], out['O'], shaper_stats


def _cp():
    from vfr import common as VC
    return VC.CKKSParams()


# ------------------------------------------------------------------------------------------- one run
def marks_table(marks):
    out = []
    for (n0, w0, c0, _), (n1, w1, c1, r1) in zip(marks[:-1], marks[1:]):
        out.append(dict(phase=n1, wall=w1 - w0, cpu=c1 - c0, peak_rss_MB=r1 / 1024.0))
    return out


def ciphertext_counts(events_R):
    """Ciphertexts and other key/ciphertext objects per message type, from R's view of every message (field names)."""
    out = {}
    for e in events_R:
        if e['ev'] not in ('send', 'recv'):
            continue
        k = ('R->O:' if e['ev'] == 'send' else 'O->R:') + e['type']
        d = out.setdefault(k, dict(messages=0, bytes=0, fields={}))
        d['messages'] += 1
        d['bytes'] += e['bytes']
        for pre, (c, b) in e['fields'].items():
            f = d['fields'].setdefault(pre, [0, 0])
            f[0] += c
            f[1] += b
    return out


def rounds(events_R):
    """Number of direction changes in the framed message sequence (R's view), i.e. one-way latencies on the
    critical path if every message waits for the previous one; the key proof's own rounds are not framed."""
    dirs = [e['ev'] for e in events_R if e['ev'] in ('send', 'recv')]
    return 1 + sum(1 for a, b in zip(dirs[:-1], dirs[1:]) if a != b) if dirs else 0


def one_run(cfg, built, rep, transport='socketpair', wan=None, publish_bench=False):
    """One run of a configuration.  Returns a JSON-able record (no ciphertexts, no data)."""
    import lcommon as lc
    ag = built['ag']
    opts = dict(omp_threads=THREADS, threads=THREADS)
    load_before, waited = cooldown()
    mem_before = meminfo()
    os.makedirs(WORK, exist_ok=True)
    import threading
    mem_min = [meminfo()['mem_available_GB']]
    stop = threading.Event()

    def _mem_watch():                        # machine-wide: both parties + harness (+ anything else)
        while not stop.wait(0.5):
            mem_min[0] = min(mem_min[0], meminfo()['mem_available_GB'])
    mw = threading.Thread(target=_mem_watch, daemon=True)
    mw.start()
    with tempfile.TemporaryDirectory(dir=WORK) as td:
        busy0, cpu0, t0 = proc_stat_busy(), self_cpu(), time.time()
        R, O, sh = run_parties(ag, built['data_R'], built['data_O'], dict(opts, solve_seed=1000 + rep),
                               dict(opts, entry_workers=THREADS, ledger_path=os.path.join(td, 'ledger.json')),
                               transport=transport, wan=wan)
        wall = time.time() - t0
        busy1, cpu1 = proc_stat_busy(), self_cpu()
    stop.set()
    mw.join()
    load_after = os.getloadavg()
    ours = cpu1 - cpu0                       # this process + its children (both parties, the shaper) during the run
    ext_load = max(0.0, (busy1 - busy0) - ours) / wall
    rec = dict(cfg=cfg['id'], sweep=cfg.get('sweep'), rep=rep, transport=transport, wan=wan,
               stamp=time.strftime('%Y-%m-%d %H:%M:%S'), git_head=git_head(), threads=THREADS, workers=THREADS,
               n_bar_O=ag.n_bar_O, n_R_max=ag.n_R_max, d_R=ag.d_R, d_O=ag.d_O, p=ag.d_R + ag.d_O + 1,
               key_proof=ag.key_proof, setting=cfg.get('setting', 'I'), eps=ag.eps_run,
               wall=wall, load_before=load_before, cooldown_s=waited, load_after=list(load_after),
               ext_load=ext_load, cpu_ours=ours, mem_before=mem_before, mem_available_min_GB=mem_min[0])
    rec['contended'] = bool(load_before > LOAD_MAX or ext_load > LOAD_MAX)
    if 'refused' in R or 'refused' in O:
        rec['refused_run'] = R.get('refused') or O.get('refused')
        return rec
    truth = built['truth']['matched']
    rec['psi_exact'] = bool(set(R['I']) == truth and all(R['pi'][i] == O['tau'][i] for i in R['pi']))
    rec['n'] = R['n']
    rec['joint'] = R['joint']
    rec['calibration'] = dict(kappa=R['calibration']['kappa'], log2_Omega_f=R['calibration']['log2_Omega_f'],
                              n_rel=R['calibration'].get('n_rel'))
    rec['timings_O'] = O['timings']
    rec['timings_R'] = R['timings']
    rec['marks_O'] = marks_table(O['marks'])
    rec['marks_R'] = marks_table(R['marks'])
    rec['phases'] = lc.measured_phases_from(R, O)
    if 'zk_keys_O' in O['timings'] or 'zk_keys_R' in R['timings']:
        rec['phases']['O.zk_verify'] = O['timings'].get('zk_keys_O') or 0.0
        rec['phases']['R.zk_prove'] = R['timings'].get('zk_keys_R') or 0.0
    rec['O_total'] = sum(v for k, v in rec['phases'].items() if k.startswith('O.'))
    rec['R_total'] = sum(v for k, v in rec['phases'].items() if k.startswith('R.'))
    rec['party_wall'] = dict(O=O['t_end'] - O['t_start'], R=R['t_end'] - R['t_start'])
    rec['peak_rss_MB'] = dict(O=max(m[3] for m in O['marks']) / 1024.0, R=max(m[3] for m in R['marks']) / 1024.0)
    rec['rusage'] = dict(O=O['rusage'], R=R['rusage'])
    rec['cpu_total'] = dict(O=O['marks'][-1][2] - O['marks'][0][2], R=R['marks'][-1][2] - R['marks'][0][2])
    rec['messages'] = R['summary']
    rec['comm_bytes'] = int(sum(v['bytes'] for v in R['summary'].values()))
    zk = [e for e in R['events'] + O['events'] if e['ev'] == 'zk']
    if zk:
        rec['zk'] = zk
        zr = [e for e in zk if e['role'] == 'prover']
        if zr:
            st = zr[0]['stats']
            rec['zk_bytes'] = int(st.get('bytes_sent', 0)) + int(st.get('bytes_recv', 0))
            rec['comm_bytes_incl_zk'] = rec['comm_bytes'] + rec['zk_bytes']
    rec['ciphertexts'] = ciphertext_counts(R['events'])
    rec['rounds_framed'] = rounds(R['events'])
    rec['events_R'] = [{k: v for k, v in e.items() if k != 'fields'} for e in R['events']]
    rec['events_O'] = [{k: v for k, v in e.items() if k != 'fields'} for e in O['events']]
    rec['t0'] = dict(R=R['t_start'], O=O['t_start'])
    rec['aggregate_detail'] = O['timings'].get('aggregate_detail')
    rec['psi_O'] = O['debug'].get('psi')
    rec['shaper'] = sh
    if publish_bench:
        rec['publish'] = publish_cost(ag, R)
    return rec


def publish_cost(ag, R, reps=3):
    """R's incremental cost of researcher-side publication noise (vfr/publish.publish_from_run) on this run's output:
    calibration, exact sampling and inference on the published releases, timed in this (parent) process with 4 BLAS
    threads available; no communication.  The exact-mode stage-1 quantile of the published noise structure is a public
    offline Monte Carlo (cached on disk); its cost is reported separately (offline_pub_quantile)."""
    import dataclasses
    from vfr import publish as PB
    agp = dataclasses.replace(ag, publish=True, eps_pub=1.0, delta_pub=1e-9)
    t = time.time()                          # first call: also computes (and caches) the exact-mode quantile
    PB.publish_from_run(agp, R, rng=np.random.default_rng(99), boot_rng=np.random.default_rng(199))
    t_first = time.time() - t
    times = []
    for k in range(reps):
        t = time.time()
        PB.publish_from_run(agp, R, rng=np.random.default_rng(k), boot_rng=np.random.default_rng(100 + k))
        times.append(time.time() - t)
    med = float(np.median(times))
    # the protocol's own solve (R's 'solve' phase) for comparison: publication replaces nothing, it adds this
    return dict(seconds=times, median=med, first_call_s=t_first, offline_pub_quantile_s=max(0.0, t_first - med),
                solve_protocol_s=R['timings'].get('solve'))


def append_jsonl(path, rec):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'a') as fh:
        fh.write(json.dumps(jsonable(rec)) + '\n')


def load_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path) as fh:
        return [json.loads(l) for l in fh if l.strip()]
