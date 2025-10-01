from firedrake import *
from kernel.lattice import init_lattice, D2Q9_VECTORS, D2Q9_WEIGHTS


def build_solver(pc: str, V, lattice, dt, tau, bc_f, problem):

    if pc == "direct":
        params = {
            "ksp_type": "preonly",
            "pc_type": "lu",
            "pc_factor_mat_solver_type": "mumps",
        }
        return LinearVariationalSolver(problem, solver_parameters=params)
    
    if pc == "iterative":
        params = {
            "ksp_type": "cg",
            "pc_type": "icc",
        }
        return LinearVariationalSolver(problem, solver_parameters=params)

    if pc == "gamg":
        params = {
            "ksp_type": "cg",
            "assembled_pc_type": "gamg",
        }
        return LinearVariationalSolver(problem, solver_parameters=params)
    
    if pc == "icc":
        params = {
            "ksp_type": "cg",
            "pc_type": "icc",
        }
        return LinearVariationalSolver(problem, solver_parameters=params)


    if pc == "aux":
        f = TestFunction(V)
        eta = TrialFunction(V)

        # --- Mass matrix contribution ---
        M_form = inner(
            as_vector([(2/dt + 1/tau) * f[i] for i in range(9)]),
            as_vector([(2/dt + 1/tau) * eta[i] for i in range(9)])
        ) * dx

        # --- Transport contribution ---
        T_form = inner(
            as_vector([dot(as_vector(D2Q9_VECTORS[i]), grad(f[i])) for i in range(9)]),
            as_vector([dot(as_vector(D2Q9_VECTORS[i]), grad(eta[i])) for i in range(9)])
        ) * dx

        aux_form = M_form + T_form

        params = {
            "ksp_type": "cg",
            "pc_type": "python",
            "pc_python_type": "firedrake.AuxiliaryOperatorPC",
        }
        appctx = {"aux": (aux_form, bc_f)}
        return LinearVariationalSolver(problem, solver_parameters=params, appctx=appctx)



    # fallback
    params = {"ksp_type": "gmres", "pc_type": "ilu"}
    return LinearVariationalSolver(problem, solver_parameters=params)