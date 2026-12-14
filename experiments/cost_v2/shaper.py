"""Userspace WAN link emulator between R and O (tc netem is not available in this container: the kernel has no
sch_netem; tbf/htb are available but give no delay).

Model of each direction: a link of rate `rate_mbit` with an unbounded FIFO queue and a one-way propagation delay of
rtt_ms / 2.  Bytes are read from the sender's loopback TCP connection as they arrive (chunks of at most CHUNK bytes);
a chunk of L bytes that arrives at time t finishes serialization at f = max(t, f_prev) + 8 L / rate and is written to
the receiver's connection at f + rtt/2.  No loss, no jitter, no TCP congestion control on the emulated path (an
idealized link: real TCP needs a window >= bandwidth x RTT, which Linux autotuning normally provides at these rates).
The sender's sendall returns once its data is in the emulator, as with a large socket buffer.

serve() runs in its own process (spawned by ccommon.run_parties) and returns per-direction byte counts and the
largest queue backlog through `stats_q` when both connections have closed.
"""
from __future__ import annotations

import heapq
import threading
import time

CHUNK = 1 << 16


def _pump(src, dst, rate_bps, delay_s, st):
    q = []                      # (deliver_at, seq, data)
    cv = threading.Condition()
    done = [False]
    seq = [0]

    def reader():
        f_prev = 0.0
        while True:
            try:
                data = src.recv(CHUNK)
            except OSError:
                data = b''
            now = time.perf_counter()
            if not data:
                with cv:
                    done[0] = True
                    cv.notify()
                return
            f = max(now, f_prev) + 8.0 * len(data) / rate_bps
            f_prev = f
            st['bytes'] += len(data)
            st['backlog_max_s'] = max(st['backlog_max_s'], f - now)
            with cv:
                heapq.heappush(q, (f + delay_s, seq[0], data))
                seq[0] += 1
                cv.notify()

    def writer():
        while True:
            with cv:
                while not q and not done[0]:
                    cv.wait()
                if not q and done[0]:
                    break
                t, _, data = q[0]
            rem = t - time.perf_counter()
            if rem > 0:
                time.sleep(rem)
            with cv:
                heapq.heappop(q)
            try:
                dst.sendall(data)
            except OSError:
                break
        try:
            import socket
            dst.shutdown(socket.SHUT_WR)
        except OSError:
            pass
    tr, tw = threading.Thread(target=reader, daemon=True), threading.Thread(target=writer, daemon=True)
    tr.start()
    tw.start()
    return tr, tw


def serve(a, b, rate_mbit, rtt_ms, stats_q):
    """a: the emulator's end of R's connection; b: its end of O's connection."""
    rate = rate_mbit * 1e6
    delay = rtt_ms / 2000.0
    st = {'R->O': dict(bytes=0, backlog_max_s=0.0), 'O->R': dict(bytes=0, backlog_max_s=0.0)}
    th = list(_pump(a, b, rate, delay, st['R->O'])) + list(_pump(b, a, rate, delay, st['O->R']))
    for t in th:
        t.join()
    for s in (a, b):
        try:
            s.close()
        except OSError:
            pass
    stats_q.put(dict(rate_mbit=rate_mbit, rtt_ms=rtt_ms, **st))
