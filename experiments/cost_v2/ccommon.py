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
    the wall time.  A run is flagged `contended` if the load before exceeds LOAD_MAX or the external load EXT_MAX;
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
LOAD_MAX = 1.5          # 1-min load average before a run (after the cool-down)
EXT_MAX = 0.5           # external load during a run (idle baseline <= 0.08); amendment 2026-12-14
COOLDOWN_MAX = 900.0
MEM_ABORT_GB = 0.6      # abort a run (terminate both parties) if MemAvailable falls below this
MB = 2 ** 20


def n_bar(n_scope):
    return int(math.ceil(n_scope / SLOTS) * SLOTS)


def code_version():
    """Short hash of the measurement code: the cost_v2 measurement scripts and the git tree of implementation/
    (vfr, zk, native).  Part of every configuration id (amendment 2026-12-14)."""
    import hashlib
    h = hashlib.sha256()
    for fn in ('ccommon.py', 'shaper.py', 'run_sweep.py', 'comp_bench.py', 'precompute_quantiles.py'):
        with open(os.path.join(HERE, fn), 'rb') as fh:
            h.update(fh.read())
    try:
        h.update(subprocess.check_output(['git', '-C', ROOT, 'rev-parse', 'HEAD:implementation'], text=True).encode())
    except Exception:  # noqa: BLE001
        h.update(b'nogit')
    return h.hexdigest()[:8]


def vm_hwm_kb():
    """This process's own peak RSS (VmHWM, KB).  ru_maxrss of a spawned child starts at the parent's lifetime peak
    (it survives exec), so it is not used for the parties (amendment 2026-12-14)."""
    with open('/proc/self/status') as fh:
        for line in fh:
            if line.startswith('VmHWM:'):
                return int(line.split()[1])
    return 0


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
                        key_proof=bool(cfg.get('key_proof', False)), releases=cfg.get('releases', 'two'), **b,
                        **dp.setting(cfg.get('setting', 'I')))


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
    from vfr import common as VC, wire

    def mark(marks, name):                   # vfr.common.mark with this process's own VmHWM instead of ru_maxrss
        marks.append((name, time.time(), time.process_time(), vm_hwm_kb()))
    VC.mark = mark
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


def _target(role, sock, args_path, q):
    try:
        import pickle
        sys.setrecursionlimit(10000)
        with open(args_path, 'rb') as fh:            # data by file, not through the spawn pipe (amendment)
            payload = pickle.load(fh)
        args, tau_keep = payload['args'], payload.get('tau_keep')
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
        # children: the key proof's forked processes; their ru_maxrss includes pages shared with the party at fork
        res['rusage'] = dict(self_vmhwm_MB=vm_hwm_kb() / 1024.0, children_maxrss_MB_upper=ch.ru_maxrss / 1024.0,
                             self_cpu=sf.ru_utime + sf.ru_stime, children_cpu=ch.ru_utime + ch.ru_stime)
        res.pop('raw', None)
        if 'tau' in res and tau_keep is not None:     # only the matched entries go back (amendment)
            res['tau'] = {i: res['tau'][i] for i in tau_keep if i in res['tau']}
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


def run_parties(ag, data_R, data_O, opts_R, opts_O, transport='socketpair', wan=None, timeout=7200, workdir=None,
                tau_keep=None, abort=None):
    """vfr.protocol.run with a choice of transport and the instrumented targets.  wan = dict(rate_mbit, rtt_ms).
    Each party's inputs are pickled to a file in `workdir` and loaded by the child, so a child that dies during
    bootstrap cannot block Process.start() on a full pipe.  abort: a threading.Event; when set (memory guard), both
    parties are terminated and the run fails."""
    import pickle
    ctx = mp.get_context('spawn')
    paths = {}
    for role, args in (('R', (ag, _cp(), data_R, opts_R)), ('O', (ag, _cp(), data_O, opts_O))):
        paths[role] = os.path.join(workdir, f'args_{role}.pkl')
        with open(paths[role], 'wb') as fh:
            pickle.dump(dict(args=args, tau_keep=tau_keep if role == 'O' else None), fh, protocol=4)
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
    pR = ctx.Process(target=_target, args=('R', sR, paths['R'], q))
    pO = ctx.Process(target=_target, args=('O', sO, paths['O'], q))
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
            if abort is not None and abort.is_set():
                errs['memory'] = f'aborted: MemAvailable below {MEM_ABORT_GB} GB'
                for p in (pR, pO):
                    if p.is_alive():
                        p.terminate()
                break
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


def _ev(events, ev, mtype, k=0):
    xs = [e for e in events if e['ev'] == ev and e.get('type') == mtype]
    return xs[k]


def _mark_t(marks, name):
    for m in marks:
        if m[0] == name:
            return m[1]
    raise KeyError(name)


def phases_from_events(R, O):
    """Per-phase wall seconds with every wait for the other party removed (amendment 2026-12-14).  Same keys as
    lcommon.measured_phases_from (the old cost table's phases); changed definitions:
      O.oprf_requests  oprf_response send call - oprf_request recv return (wall; the old value was CPU time of a
                       4-thread call);
      O.keygen         O's 'keygen' mark - keygen_R recv return (loading R's keys, and the key proof's verification
                       when on; the old value included waiting for R's key generation and the transfer);
      R.oprf           (oprf_request send call - R's 'keygen' mark) + (R's 'oprf' mark - oprf_response recv return)
                       (blinding + finalizing, wall; the old value was CPU time);
      R.psi_link       R's whole link phase after the OPRF ('oprf' mark to 'psi' mark) minus the time blocked in the
                       psi_response receives (BFV keygen, cuckoo hashing, queries, decoding) - new key.
    The others (the parties' own timers) contain no waiting and are unchanged."""
    TO, TR = O['timings'], R['timings']
    eO, eR = O['events'], R['events']
    rel = TO.get('release', {})
    o_req = _ev(eO, 'recv', 'oprf_request')
    o_resp = _ev(eO, 'send', 'oprf_response')
    o_key = _ev(eO, 'recv', 'keygen_R')
    r_req = _ev(eR, 'send', 'oprf_request')
    r_resp = _ev(eR, 'recv', 'oprf_response')
    waits = sum(e['t_done'] - e['t_call'] for e in eR if e['ev'] == 'recv' and e['type'] == 'psi_response')
    return {
        'O.oprf_self': TO['psi_oprf_self'],
        'O.psi_preprocess': TO['psi_preprocess'],
        'O.oprf_requests': o_resp['t_call'] - o_req['t_done'],
        'O.psi_eval': TO['psi_eval'],
        'O.psi_sanitize': TO['psi_sanitize'],
        'O.upload_convert': TO['upload_load'],
        'O.aggregate': TO['aggregate'],
        'O.release': sum(v['sample'] + v['rerandomize'] for v in rel.values()),
        'O.keygen': _mark_t(O['marks'], 'keygen') - o_key['t_done'],
        'R.oprf': (r_req['t_call'] - _mark_t(R['marks'], 'keygen')) + (_mark_t(R['marks'], 'oprf') - r_resp['t_done']),
        'R.psi_bfv': TR['psi_query'] + TR['psi_decode'],
        'R.psi_link': _mark_t(R['marks'], 'psi') - _mark_t(R['marks'], 'oprf') - waits,
        'R.upload_encrypt': TR['upload_encrypt'],
        'R.keygen': TR['keygen_R'],
        'R.release': sum(TR.get('release_R', {}).values()),
    }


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
    import threading
    ag = built['ag']
    opts = dict(omp_threads=THREADS, threads=THREADS)
    load_before, waited = cooldown()
    mem_before = meminfo()
    os.makedirs(WORK, exist_ok=True)
    mem_min = [meminfo()['mem_available_GB']]
    stop, abort = threading.Event(), threading.Event()

    def _mem_watch():                        # machine-wide: both parties + harness (+ anything else)
        while not stop.wait(0.5):
            mem_min[0] = min(mem_min[0], meminfo()['mem_available_GB'])
            if mem_min[0] < MEM_ABORT_GB:
                abort.set()
    mw = threading.Thread(target=_mem_watch, daemon=True)
    mw.start()
    with tempfile.TemporaryDirectory(dir=WORK) as td:
        busy0, cpu0, t0 = proc_stat_busy(), self_cpu(), time.time()
        try:
            R, O, sh = run_parties(ag, built['data_R'], built['data_O'], dict(opts, solve_seed=1000 + rep),
                                   dict(opts, entry_workers=THREADS, ledger_path=os.path.join(td, 'ledger.json')),
                                   transport=transport, wan=wan, workdir=td,
                                   tau_keep=sorted(built['truth']['matched']), abort=abort)
        finally:
            stop.set()
            mw.join()
        wall = time.time() - t0
        busy1, cpu1 = proc_stat_busy(), self_cpu()
    load_after = os.getloadavg()
    ours = cpu1 - cpu0                       # this process + its children (both parties, the shaper) during the run
    ext_load = max(0.0, (busy1 - busy0) - ours) / wall
    rec = dict(cfg=cfg['id'], sweep=cfg.get('sweep'), rep=rep, transport=transport, wan=wan,
               stamp=time.strftime('%Y-%m-%d %H:%M:%S'), git_head=git_head(), code_version=code_version(),
               threads=THREADS, workers=THREADS,
               n_bar_O=ag.n_bar_O, n_R_max=ag.n_R_max, d_R=ag.d_R, d_O=ag.d_O, p=ag.d_R + ag.d_O + 1,
               key_proof=ag.key_proof, setting=cfg.get('setting', 'I'), eps=ag.eps_run, releases=ag.releases,
               wall=wall, load_before=load_before, cooldown_s=waited, load_after=list(load_after),
               ext_load=ext_load, cpu_ours=ours, mem_before=mem_before, mem_available_min_GB=mem_min[0])
    rec['contended'] = bool(load_before > LOAD_MAX or ext_load > EXT_MAX)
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
    rec['phases'] = phases_from_events(R, O)
    rec['phases_old_def'] = lc.measured_phases_from(R, O)      # the old table's definitions, for old-vs-new rows
    # the key proof is inside keygen_R / O.keygen; reported separately but never added again
    rec['zk_time'] = dict(R=R['timings'].get('zk_keys_R'), O=O['timings'].get('zk_keys_O'))
    rec['O_total'] = sum(v for k, v in rec['phases'].items() if k.startswith('O.'))
    rec['R_total'] = sum(v for k, v in rec['phases'].items() if k.startswith('R.') and k != 'R.psi_bfv')
    rec['O_total_old_def'] = sum(v for k, v in rec['phases_old_def'].items() if k.startswith('O.'))
    rec['party_wall'] = dict(O=O['t_end'] - O['t_start'], R=R['t_end'] - R['t_start'])
    rec['peak_rss_MB'] = dict(O=max(m[3] for m in O['marks']) / 1024.0, R=max(m[3] for m in R['marks']) / 1024.0)
    rec['rusage'] = dict(O=O['rusage'], R=R['rusage'])
    rec['cpu_total'] = dict(O=O['marks'][-1][2] - O['marks'][0][2], R=R['marks'][-1][2] - R['marks'][0][2])
    rec['messages'] = R['summary']
    rec['comm_bytes'] = int(sum(v['bytes'] for v in R['summary'].values()))   # frames, without the length prefix
    n_msg = int(sum(v['count'] for v in R['summary'].values()))
    rec['n_messages'] = n_msg
    rec['comm_bytes_wire'] = rec['comm_bytes'] + 8 * n_msg                  # + the 8-byte length prefix per frame
    zk = [e for e in R['events'] + O['events'] if e['ev'] == 'zk']
    if zk:
        rec['zk'] = zk
        zr = [e for e in zk if e['role'] == 'prover']
        if zr:
            st = zr[0]['stats']
            rec['zk_bytes'] = int(st.get('bytes_sent', 0)) + int(st.get('bytes_recv', 0))
            rec['comm_bytes_incl_zk'] = rec['comm_bytes_wire'] + rec['zk_bytes']
    rec['ciphertexts'] = ciphertext_counts(R['events'])
    rec['rounds_framed'] = rounds(R['events'])
    rec['events_R'] = [{k: v for k, v in e.items() if k != 'fields'} for e in R['events']]
    rec['events_O'] = [{k: v for k, v in e.items() if k != 'fields'} for e in O['events']]
    rec['t0'] = dict(R=R['t_start'], O=O['t_start'])
    rec['aggregate_detail'] = O['timings'].get('aggregate_detail')
    rec['psi_O'] = O['debug'].get('psi')
    rec['shaper'] = sh
    if publish_bench:
        try:                                 # a failure here must not lose the run's record
            rec['publish'] = publish_cost(ag, R)
        except Exception as exc:  # noqa: BLE001
            rec['publish'] = dict(error=repr(exc)[:2000])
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
    out = []
    with open(path) as fh:
        for line in fh:
            if not line.strip():
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:         # a line truncated by a crash
                continue
    return out
