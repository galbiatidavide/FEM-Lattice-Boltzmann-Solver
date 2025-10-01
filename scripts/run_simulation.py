#!/usr/bin/env python3
import time
import os
from kernel.mesh_utils import load_mesh
from kernel.lattice import init_lattice, D2Q9_VECTORS, D2Q9_WEIGHTS
from kernel.equilibrium import compute_equilibrium
from kernel.macroscopic import compute_macroscopic_fields
from kernel.problems import initialization_problem_forms
from kernel.boundary import _build_bc_f
from kernel.build_solver import build_solver
from firedrake import *


def solve(mesh_path: str, dt: float = 0.03, tau: float = 0.05, nsteps: int = 50, pc: str = "gamg", output_dir: str | None = None):
    mesh = load_mesh(mesh_path)
    lattice = init_lattice(mesh)

    V = VectorFunctionSpace(mesh, "CG", degree=1, dim=9)
    V_momentum = VectorFunctionSpace(mesh, "CG", degree=1, dim=2)
    V_density = FunctionSpace(mesh, "CG", degree=1)

    f = TrialFunction(V)
    eta = TestFunction(V)

    rho = Function(V_density, name="Density").assign(Constant(1.0))
    u = Function(V_momentum, name="Velocity")

    fh = Function(V, name="DistributionFunctions")
    f_eq = Function(V, name="EquilibriumDistributionFunctions")
    f_old = Function(V, name="OldDistributionFunctions")
    f_eq_old = Function(V, name="OldEquilibriumDistributionFunctions")
    u_bcs = {1: Constant((0.0, 0.0)), 2: Constant((0.0, 0.0)), 3: Constant((0.0, 0.0)), 4: Constant((1, 0.0))}      
    bc_f = _build_bc_f(V, V_momentum, rho, u_bcs, D2Q9_VECTORS, D2Q9_WEIGHTS)

    compute_equilibrium(rho, u, f_eq, D2Q9_VECTORS, D2Q9_WEIGHTS)
    fh.assign(f_eq)
    f_old.assign(f_eq)
    f_eq_old.assign(f_eq)
    f_eq_new = Function(V, name="EquilibriumDistributionFunctions_new")


    K, Pe = initialization_problem_forms(f, eta, f_eq, f_eq_old, f_old, lattice, dt, tau)
    problem = LinearVariationalProblem(K, Pe, fh, bcs=bc_f)
    solver = build_solver(pc, V, lattice, dt, tau, bc_f, problem)

    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        outfileU = File(os.path.join(output_dir, "velocity.pvd"))
        outfileRho = File(os.path.join(output_dir, "density.pvd"))
    else:
        outfileU = outfileRho = None


    for k in range(1, nsteps + 1):
        solver.solve()
        u_old = Function(u.function_space(), name="Velocity_old")
        u_old.assign(u)


        compute_macroscopic_fields(fh, rho, u, D2Q9_VECTORS)
        l2_norm = norm(u - u_old, 'L2') / norm(u, 'L2')
        print(f"L2 norm between u and u_old: {l2_norm}")
        compute_equilibrium(rho, u, f_eq_new, D2Q9_VECTORS, D2Q9_WEIGHTS)
        f_old.assign(fh)
        f_eq_old.assign(f_eq)
        f_eq.assign(f_eq_new)
        if outfileRho:
            outfileRho.write(rho, time=k)
        if outfileU:
            outfileU.write(u, time=k)

        print(f"Step {k} completed.")



def main():
    mesh_path = "/home/dave/FEMLBE/3_ref.msh"
    output_dir = "/home/dave/FEMLBE/results"
    start = time.time()

    Re = 100

    nu = 1*1/Re  # Kinematic viscosity

    tau = 3*nu

    print(f"Using tau = {tau}")

    solve(mesh_path=mesh_path, dt=0.02, tau=tau, nsteps=1000, pc="aux", output_dir=output_dir)

    elapsed = time.time() - start
    print("Simulation completed in time {:.2f} seconds.".format(elapsed))


if __name__ == "__main__":
    main()
