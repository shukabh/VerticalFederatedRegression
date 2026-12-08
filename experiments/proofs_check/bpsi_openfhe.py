"""Worst-case evaluation noise of the PSI replies for the algorithm OpenFHE 1.5.1 actually runs (crypto proofs, Part A,
Lemma "OpenFHE's BFVrns operations" and Proposition "The reply's evaluation noise in OpenFHE 1.5.1").

What the implementation's BFVCore (implementation/native/vfr_native.cpp) gets from OpenFHE 1.5.1 at the PSI
parameters (N_B = 2^14, t = 4293918721, multiplicative depth 7, HEStd_128_classic, HPSPOVERQLEVELED):
  * key switching BV with digitSize 0 (one digit per RNS limb), STANDARD encryption, ternary secret, sigma = 3.19,
    noise scale 1; Q = q_0 ... q_6 (seven primes just below 2^60); the auxiliary basis R = r_0 ... r_6 (the next seven
    primes = 1 mod 2N below q_6), P_l = r_0 ... r_l;
  * FindLevelsToDrop (a public function of the noise-scale degree): the products whose inputs have degree <= 2 drop
    no limb, the product whose larger input has degree 3 drops one limb of ct1 (Q -> Q_5) and its relinearization
    (degree 4) drops one limb (Q -> Q_5).  Checked against the library by calling the exported symbol
    lbcrypto::FindLevelsToDrop (scratch program; output reproduced in DROPS below).
The constants of the lemma: scale-and-round error |eps| <= DELTA = 2^13 (exact rounding 1/2 plus the double-precision
error of HPS's fractional sum, <= 7 * 1028), fast-base-conversion offset theta in [0, 7), lifts of base extensions
bounded by (1/2 + 2^-46) times the modulus, wrap bound kappa = (N + 4)/2, BV digits centred (<= q_i / 2)."""
import math
from fractions import Fraction as Fr

N, t, D, B_e = 2 ** 14, 4293918721, 64, 27
Q_PRIMES = [1152921504606748673, 1152921504606683137, 1152921504606584833, 1152921504605962241,
            1152921504604979201, 1152921504600260609, 1152921504599080961]
R_PRIMES = [1152921504598720513, 1152921504597114881, 1152921504597016577, 1152921504596525057,
            1152921504595968001, 1152921504595640321, 1152921504594952193]
K = len(Q_PRIMES)
REPLY_TOWERS = 2
DELTA = Fr(2) ** 13         # |round error| of one OpenFHE ScaleAndRound, rounding included
THETA = Fr(K)               # fast base conversion offset in ApproxSwitchCRTBasis, in [0, K)
KAPPA = Fr(N + 4, 2)        # wrap bound of the integer lifts used by OpenFHE
QMAX = max(Q_PRIMES)
DROPS = {0: (0, 0), 1: (0, 0), 2: (1, 1)}   # product level j (inputs of degree <= j+1): (mult drop, relin drop)

Q = math.prod(Q_PRIMES)


def Ql(drop):   # product of the first K - drop limbs
    return math.prod(Q_PRIMES[:K - drop])


def Pl(drop):
    return math.prod(R_PRIMES[:K - drop])


def F_core(E1, E2):
    """The textbook product bound of Proposition 7.7 at modulus Q (wrap bound KAPPA), without rounding/relin terms."""
    return (Fr(N) * t * t / 4 + t * (Fr(N) * t / 4 + Fr(1, 2)) + Fr(N) * t / 2 * (E1 + E2) + Fr(t) * N / Q * E1 * E2
            + Fr(N) * t * t * KAPPA + Fr(t) * N * KAPPA * (E1 + E2))


def product_openfhe(E, j):
    dm, dr = DROPS[j]
    E1 = E + (Fr(Q, Ql(dm)) * DELTA * (1 + N) if dm else 0)          # ct1 scaled Q -> Q_l (only if a limb is dropped)
    E2 = E + Fr(Q, Pl(dm)) * THETA * (1 + N)                         # ct2 scaled Q -> P_l (always)
    mult = F_core(E1, E2) + Fr(Q, Ql(dm)) * DELTA * (1 + N + N * N)  # tensor scale-and-round, expanded back to Q
    lr = K - dr                                                       # limbs used by the relinearization
    relin = Fr(Q, Ql(dr)) * ((DELTA * N * N if dr else 0) + lr * N * Fr(QMAX, 2) * B_e)
    return mult + relin, dict(mult_extra=Fr(Q, Ql(dm)) * DELTA * (1 + N + N * N), relin=relin, E1=E1, E2=E2)


def F_model(E1, E2, E_rl=0, E_rns=0):
    k = Fr(N + 3, 2)
    return (Fr(N) * t * t / 4 + t * (Fr(N) * t / 4 + Fr(1, 2)) + Fr(N) * t / 2 * (E1 + E2) + Fr(t) * N / Q * E1 * E2
            + Fr(N) * t * t * k + Fr(t) * N * k * (E1 + E2) + Fr(1 + N + N * N, 2) + E_rl + E_rns)


def lg(x):
    return math.log2(x) if x > 0 else float('-inf')


def main():
    qprime = math.prod(Q_PRIMES[:REPLY_TOWERS])
    print(f'log2 Q = {lg(Q):.4f}, log2 q\' = {lg(qprime):.4f}, Q/(2t) = 2^{lg(Fr(Q, 2 * t)):.2f}')
    # -- OpenFHE bound
    E = Fr(B_e + t)                       # fresh secret-key encryption under the encoding ceil(Q/t) m, m in [0, t)
    print(f'OpenFHE: E_0 = 2^{lg(E):.2f}')
    for j in range(3):
        E, info = product_openfhe(E, j)
        print(f'  level {j + 1}: drops (mult, relin) = {DROPS[j]}, E_{j + 1} = 2^{lg(E):.2f} '
              f'(scale-and-round term 2^{lg(info["mult_extra"]):.2f}, relinearization 2^{lg(info["relin"]):.2f})')
        assert E < Fr(Q, 4)
    E_eval = D * (Fr(N) * t * E + t * (Fr(N) * t / 2 + Fr(1, 2))) + Fr(t) * (D + 3) / 2 + t
    w = math.sqrt(N) * float(E_eval * Fr(qprime, Q))
    print(f'  E_eval = 2^{lg(E_eval):.2f} (< Q/(2t) = 2^{lg(Fr(Q, 2 * t)):.2f}); '
          f'||w_eval||_2 <= sqrt(N) E_eval q\'/Q = 2^{lg(w):.2f}')
    # -- textbook model of Proposition 7.7 (for comparison)
    Em = Fr(B_e * (2 * N + 1))
    for _ in range(3):
        Em = F_model(Em, Em, Fr(2) ** 26, 0)
    Em_eval = D * (Fr(N) * t / 2 * Em + t * (Fr(N) * t / 4 + Fr(1, 2))) + Fr(t) * (D + 1) / 2
    print(f'model (old Prop. 7.7, E_rl = 2^26, E_rns = 0): E_3 = 2^{lg(Em):.2f}, E_eval = 2^{lg(Em_eval):.2f}, '
          f'||w_eval||_2 <= 2^{lg(math.sqrt(N) * float(Em_eval * Fr(qprime, Q))):.2f}')
    # -- Compress: iterated exact rounding, factor on the rounding part of B_err
    qmin = min(Q_PRIMES)
    fac = sum(Fr(1, qmin) ** i for i in range(K - REPLY_TOWERS))
    rnd = math.sqrt(N) / 2 + N ** 1.5 / 2
    print(f'Compress: {K - REPLY_TOWERS} exact centred roundings; rounding part <= {float(fac):.20f} x '
          f'(sqrt(N)/2 + N^1.5/2) per ciphertext, excess 2^{lg(2 * rnd * float(fac - 1)):.2f} for both')
    budget = 1 - w - 2 * rnd * float(fac - 1)
    print(f'slack left in the "+1" of B_err: {budget:.12f}')
    assert budget > 0.99


if __name__ == '__main__':
    main()
