"""Rule (N) is not a filter (composition proof, Part C, Proposition 5.11 and Remark 4.4).

Two runs.  Run 1 is a Gaussian step Y ~ N(mu0, 1) under D and N(0, 1) under D' (zCDP cost rho0 = mu0^2 / 2, no
slack).  If Y >= t the coalition requests run A, a Gaussian step of cost rhoA (no slack) with
delta_G(rho0 + rhoA, eps) = delta_L; otherwise run B, of zCDP cost 0 and slack gamma_B = (delta_L - delta_G(rho0, eps))
/ (1 + e^eps), whose output is w with probability 2 gamma_B under D and 0 under D' (both within statistical distance
gamma_B of the data-independent step that outputs w with probability gamma_B).  Every trajectory satisfies rule (N)
with the exact privacy profile delta_G of the Gaussian, with equality; the same rule is valid for runs fixed in
advance (the composition of Gaussians is a Gaussian).  The script computes the exact hockey-stick divergence
E_eps(view(D) || view(D')) of the adaptive composition and compares it with delta_L.

    python experiments/proofs_check/rule_n_adaptive.py
"""
import math

from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.stats import norm


def hs_gauss(mu, e):
    """E_e(N(mu, 1) || N(0, 1)) for any real e (the privacy profile of the Gaussian mechanism)."""
    return norm.cdf(-e / mu + mu / 2) - math.exp(e) * norm.cdf(-e / mu - mu / 2)


def delta_G(rho, eps):
    return hs_gauss(math.sqrt(2 * rho), eps)


def rho_G(d, eps):
    return brentq(lambda r: delta_G(r, eps) - d, 1e-9, 100, xtol=1e-15, rtol=1e-14)


def adaptive_hs(eps, dL, f, t):
    rho_full = rho_G(dL, eps)
    rho0, rhoA = f * rho_full, (1 - f) * rho_full
    mu0, muA = math.sqrt(2 * rho0), math.sqrt(2 * rhoA)
    gB = (dL - delta_G(rho0, eps)) / (1 + math.exp(eps))
    L1 = lambda y: mu0 * y - mu0 ** 2 / 2                       # privacy loss of run 1 at output y
    # branch A: E_eps of the pair (phi(y - mu0) N(muA,1), e^eps phi(y) N(0,1)) = phi(y - mu0) E_{eps - L1(y)}(...)
    pts = [t + k for k in range(0, 13)]
    A = sum(quad(lambda y: norm.pdf(y - mu0) * hs_gauss(muA, eps - L1(y)), a, b, epsabs=0, epsrel=1e-11, limit=200)[0]
            for a, b in zip(pts, pts[1:]))
    PB = norm.cdf(t - mu0)
    third = quad(lambda y: max(norm.pdf(y - mu0) * (1 - 2 * gB) - math.exp(eps) * norm.pdf(y), 0.0), t - 12, t,
                 epsabs=0, epsrel=1e-11, limit=200)[0]
    B = 2 * gB * PB + third
    always_A = sum(quad(lambda y: norm.pdf(y - mu0) * hs_gauss(muA, eps - L1(y)), a, b, epsabs=0, epsrel=1e-11,
                        limit=200)[0] for a, b in zip([-12 + k for k in range(25)], [-11 + k for k in range(25)]))
    return dict(rho_full=rho_full, rho0=rho0, rhoA=rhoA, mu0=mu0, gamma_B=gB, P_A=1 - PB, A=A / dL, B=B / dL,
                HS=(A + B) / dL, always_A=always_A / dL,
                ruleA=delta_G(rho0 + rhoA, eps) / dL, ruleB=(delta_G(rho0, eps) + (1 + math.exp(eps)) * gB) / dL)


if __name__ == '__main__':
    for eps, dL, f, t in [(1.0, 1e-6, 0.7, 2.5), (10.0, 1e-6, 0.8, 3.5)]:
        r = adaptive_hs(eps, dL, f, t)
        print(f'eps_L = {eps:g}, delta_L = {dL:g}, rho0 = {f} rho_G(delta_L), threshold t = {t}:')
        print('  ' + ', '.join(f'{k} = {v:.6g}' for k, v in r.items()))
        print(f'  => E_eps(view(D) || view(D\')) = {r["HS"]:.6f} delta_L (rule (N) holds on both trajectories: '
              f'{r["ruleA"]:.9f}, {r["ruleB"]:.9f}; the non-adaptive composition A gives {r["always_A"]:.6f})')
