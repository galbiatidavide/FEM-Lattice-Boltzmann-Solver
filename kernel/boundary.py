from firedrake import *

def _build_bc_f(V, V_momentum, rho, u_bcs, e_vectors, w):
    u = Function(V_momentum, name="Velocity (temp)")
    bc_f = []
    for marker, u_val in u_bcs.items():
        DirichletBC(V_momentum, u_val, marker).apply(u)
        for i in range(9):
            e = e_vectors[i]
            u_dot_e = dot(u_val, e)
            u_sq = dot(u_val, u_val)
            f_eq_i_expr = w[i] * rho * (1 + 3*u_dot_e + 4.5*u_dot_e**2 - 1.5*u_sq)
            bc_f.append(DirichletBC(V.sub(i), f_eq_i_expr, marker))
    return bc_f