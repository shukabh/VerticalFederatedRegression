"""Regression test (DEVIATIONS A31): the CSPRNG's ChaCha20 block counter starts at 0 and the stream is rekeyed
before it would overflow.  Until 2026-12-15 the 16-byte ChaCha20 'nonce' (4-byte little-endian counter + 12-byte
nonce in `cryptography`) was entirely random, so the counter could overflow within a run (one crash in 380
encrypted runs, reports/encrypted_1r/README.md)."""
import numpy as np
import pytest
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms

from vfr import sampler as S


def test_counter_bytes_are_zero():
    for _ in range(20):
        r = S.CSPRNG()
        assert len(r.nonce) == 16 and r.nonce[:4] == b'\0\0\0\0'
        assert r._left == (1 << 32) * 64
    assert len({S.CSPRNG().nonce[4:] for _ in range(20)}) == 20          # the 12-byte nonce is random


def test_keystream_is_chacha20_from_counter_zero():
    r = S.CSPRNG(chunk=256)
    ref = Cipher(algorithms.ChaCha20(r.key, r.nonce), mode=None).encryptor().update(b'\0' * 1000)
    assert r.bytes(1000) == ref


@pytest.mark.parametrize('chunk', [64, 1000, 1 << 20])
def test_draws_past_the_counter_limit(chunk):
    """Start 3 blocks below 2^32 and draw well past it: no overflow, the first stream is used up to its last block,
    then a fresh key and nonce (counter 0) continue."""
    r = S.CSPRNG(chunk=chunk, _counter_start=(1 << 32) - 3)
    k0, n0 = r.key, r.nonce
    assert n0[:4] == ((1 << 32) - 3).to_bytes(4, 'little')
    out = r.bytes(3 * 64 + 500) + r.bytes(5000)
    assert len(out) == 3 * 64 + 5500 and r.rekeys >= 1
    ref = Cipher(algorithms.ChaCha20(k0, n0), mode=None).encryptor().update(b'\0' * 3 * 64)
    assert out[:3 * 64] == ref                                            # the first stream's last three blocks
    assert r.nonce[:4] == b'\0\0\0\0' and r.key != k0
    # the samplers keep working past the boundary
    r2 = S.CSPRNG(chunk=chunk, _counter_start=(1 << 32) - 2)
    x = r2.uniform_mod_array(2 ** 61 - 1, 5000)
    assert x.shape == (5000,) and int(x.max()) < 2 ** 61 - 1 and r2.rekeys >= 1
    assert np.unique(x).size > 4990


def test_old_layout_would_overflow():
    """The failure mode itself: a counter 2 blocks below the limit cannot produce 3 blocks."""
    import os
    e = Cipher(algorithms.ChaCha20(os.urandom(32), ((1 << 32) - 2).to_bytes(4, 'little') + os.urandom(12)),
               mode=None).encryptor()
    e.update(b'\0' * 128)
    with pytest.raises(ValueError, match='overflow'):
        e.update(b'\0')
