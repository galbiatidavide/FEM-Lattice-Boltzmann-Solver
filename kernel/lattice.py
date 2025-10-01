import numpy as np
from firedrake import *


D2Q9_VECTORS = [Constant(as_vector((0, 0))), Constant(as_vector((1, 0))), Constant(as_vector((0, 1))), Constant(as_vector((-1, 0))), Constant(as_vector((0, -1))), Constant(as_vector((1, 1))), Constant(as_vector((-1, 1))), Constant(as_vector((-1, -1))), Constant(as_vector((1, -1)))]

D2Q9_WEIGHTS = [4/9] + [1/9]*4 + [1/36]*4

def init_lattice(mesh):
    T = TensorFunctionSpace(mesh, "DG", 0, shape=(9,2))
    lattice = Function(T, name="LatticeMatrix")

    e_array = np.zeros((mesh.num_cells(), 9, 2))
    for i, (ex, ey) in enumerate(D2Q9_VECTORS):
        e_array[:, i, 0] = ex
        e_array[:, i, 1] = ey
    lattice.dat.data[:] = e_array
    return lattice
