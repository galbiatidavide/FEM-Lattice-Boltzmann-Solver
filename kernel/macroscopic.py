from firedrake import *


def compute_macroscopic_fields(f, rho, u, e_vectors):
    """
    Compute density and velocity from distribution functions.

    Parameters
    ----------
    f : Function(V)                # distribution functions, dim=9
    rho : Function(V_density)      # scalar density
    u : Function(V_momentum)       # velocity vector (dim=2)
    e_vectors : list of tuples     # list of (ex, ey) for D2Q9
    """

    max_rho_expr = 0

    # Calcola densità: somma dei f_i
    rho_expr = sum(f[i] for i in range(9))

    if assemble(rho_expr*dx) > max_rho_expr:
        max_rho_expr = assemble(rho_expr*dx)

    # Calcola momento: somma f_i * e_i
    u_expr = as_vector([
        sum(f[i] * e_vectors[i][0]  for i in range(9)),
        sum(f[i] * e_vectors[i][1]  for i in range(9)),
    ])

    # Assegna ai campi

    rho.project(rho_expr)
    u.project(u_expr / rho)