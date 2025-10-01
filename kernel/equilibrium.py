from firedrake import *


def compute_equilibrium(rho, u, f_eq, e_vectors, w):
    """
    Compute LBE equilibrium distribution (D2Q9) and fill f_eq.

    Parameters
    ----------
    rho : Function(V_density)
        Density field
    u : Function(V_momentum)
        Velocity field (2D)
    f_eq : Function(V)
        Output equilibrium distributions, dim=9
    e_vectors : list of tuple
        Lattice directions [(ex,ey), ...] length=9
    w : list of float
        Lattice weights, length=9
    """
    # Norm squared of velocity
    u_sq = dot(u, u)

    f_eq_exprs = []
    for i in range(9):
        e = as_vector(e_vectors[i])
        cu = dot(u, e)
        f_eq_i = w[i] * rho * (1 + 3*cu + 4.5*cu**2 - 1.5*u_sq)
        f_eq_exprs.append(f_eq_i)

    f_eq_expr = as_vector(f_eq_exprs)

    # Interpolazione sullo spazio V
    f_eq.interpolate(f_eq_expr)
    
