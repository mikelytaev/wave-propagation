from inspect import signature
from itertools import zip_longest

import mpmath
import cmath as cm
import numpy as np


def polynomial_roots(coefficients, maxsteps):
    """Roots for coefficients in ascending order across mpmath versions."""
    if 'asc' in signature(mpmath.polyroots).parameters:
        return mpmath.polyroots(coefficients, maxsteps=maxsteps, asc=True)
    return mpmath.polyroots(coefficients[::-1], maxsteps=maxsteps)


def ratinterp_propagator_coefs(*, order, beta, dx, xi_a, xi_b, tol=1e-14):
    """
    Rational interpolation of the propagator on an interval.

    Approximates P(xi) = exp(i*beta*dx*(sqrt(1+xi) - 1)) on [xi_a, xi_b]
    using Chebyshev-type rational interpolation (Gonnet-Pachon-Trefethen).

    Returns the same (a_l, b_l), c0 product-form as pade_propagator_coefs:
        P(xi) ~ c0 * prod_l (1 + a_l*xi) / (1 + b_l*xi)

    Parameters
    ----------
    order : tuple (m, n)
        Numerator/denominator degrees of the rational approximant.
    beta : float
        Reference propagation constant.
    dx : float
        Longitudinal grid step (m).
    xi_a, xi_b : float
        Interval bounds for the approximation (xi_a < xi_b, xi_a > -1).
    tol : float
        Robustness tolerance for ratinterp (default 1e-14).

    Returns
    -------
    coefs : list of (a_l, b_l) tuples
    c0 : complex
    """
    from pywaveprop.utils.ratinterp import ratinterp

    m, n = order
    beta_dx = beta * dx

    def propagator(xi):
        xi = np.asarray(xi, dtype=complex)
        return np.exp(1j * beta_dx * (np.sqrt(1.0 + xi) - 1.0))

    r = ratinterp(propagator, m, n, dom=(xi_a, xi_b), tol=tol)

    # Extract roots of numerator and denominator in Chebyshev basis,
    # mapped to the physical [xi_a, xi_b] domain.
    a_dom, b_dom = r.domain
    if r.basis == "monomial":
        num_roots_xi = np.polynomial.polynomial.polyroots(r.p)
        den_roots_xi = np.polynomial.polynomial.polyroots(r.q)
    else:
        num_roots_cheb = np.polynomial.chebyshev.Chebyshev(r.p).roots()
        den_roots_cheb = np.polynomial.chebyshev.Chebyshev(r.q).roots()
        num_roots_xi = 0.5 * (a_dom + b_dom) + 0.5 * (b_dom - a_dom) * num_roots_cheb
        den_roots_xi = 0.5 * (a_dom + b_dom) + 0.5 * (b_dom - a_dom) * den_roots_cheb

    # Convert from root form r(xi) = C * prod(xi - r_k) / prod(xi - s_k)
    # to product form P(xi) ~ c0 * prod(1 + a_l * xi) / (1 + b_l * xi)
    # where a_l = -1/r_k, b_l = -1/s_k
    a_coefs = [-1.0 / complex(root) for root in num_roots_xi]
    b_coefs = [-1.0 / complex(root) for root in den_roots_xi]

    coefs = list(zip_longest(a_coefs, b_coefs, fillvalue=0.0j))

    # Compute c0 so that the product form matches r(xi) at xi=0
    product_at_0 = 1.0 + 0j
    for a_l, b_l in coefs:
        product_at_0 *= (1 + a_l * 0.0) / (1 + b_l * 0.0)
    # product_at_0 is 1.0 by construction, so c0 = r(0)
    c0 = complex(r(0.0))

    return coefs, c0


def pade_sqrt_coefs(n):
    n_arr = np.arange(1, n+1)
    a_n = 2 / (2*n + 1) * np.sin(n_arr * cm.pi / (2 * n + 1))**2
    b_n = np.cos(n_arr * cm.pi / (2 * n + 1)) ** 2
    return a_n, b_n


def pade_sqrt(z, a_n, b_n, alpha=0):
    alpha = alpha * cm.pi / 180
    return cm.exp(1j*alpha/2) * (1 + sum([a * ((1 + z) * cm.exp(-1j*alpha) - 1) / (1 + b * ((1 + z) * cm.exp(-1j*alpha) - 1)) for (a, b) in zip(a_n, b_n)]))


def pade_propagator_coefs(*, pade_order, diff2=lambda x: x, beta, dx, spe=False, alpha_deg=0, a0=0.0):
    """
    Pade approximation of the exponential propagator of the form \\prod_{l=1}^{p}\\frac{1+a_{l}L}{1+b_{l}L}
    :param pade_order: order of Pade approximation, tuple, for ex (7, 8)
    :param diff2:
    :param beta: propagation constant
    :param dx: longitudinal grid step (m)
    :param spe: use standard narrow angle parabolic equation (Schröder's equation)
    :param alpha_deg: rotation angle, see F. A. Milinazzo et. al. Rational square-root approximations for parabolic equation algorithms. 1997. Acoustical Society of America.
    :return: [(a_1, b_1), (a_2, b_2),...(a_p, b_p)], if pade_order[0]!=pade_order[1] extra coefs. are filled with 0
    """

    mpmath.mp.dps = 63
    if spe:
        def sqrt_1plus(x):
            return 1 + x / 2
    elif alpha_deg == 0:
        def sqrt_1plus(x):
            return mpmath.mp.sqrt(1 + x)
    else:
        a_n, b_n = pade_sqrt_coefs(pade_order[1])

        def sqrt_1plus(x):
            return pade_sqrt(x, a_n, b_n, alpha_deg)

    def propagator_func(s):
        return mpmath.mp.exp(1j * beta * dx * (sqrt_1plus(diff2(s)) - 1))

    t = mpmath.taylor(propagator_func, a0, pade_order[0] + pade_order[1] + 2)
    p, q = mpmath.pade(t, pade_order[0], pade_order[1])
    p0 = p[-1]
    q0 = q[-1]
    p = [t / p0 for t in p]
    q = [t / q0 for t in q]
    try:
        p_roots = polynomial_roots(p, maxsteps=5000)
        q_roots = polynomial_roots(q, maxsteps=5000)
    except:
        return list(zip_longest([0j] * (len(p)-1), [0j] * (len(q)-1), fillvalue=0.0j)), 1.0+0j
    pade_coefs = list(zip_longest([-1 / complex(v) / (1 - a0 * (-1 / complex(v))) for v in p_roots],
                                       [-1 / complex(v) / (1 - a0 * (-1 / complex(v))) for v in q_roots],
                                       fillvalue=0.0j))
    c0 = p0 / q0
    for t in p_roots:
        c0 *= -t * (1 - a0 * (-1 / complex(t)))
    for t in q_roots:
        c0 /= -t * (1 - a0 * (-1 / complex(t)))
    return pade_coefs, complex(c0)
