from firedrake import *
import matplotlib.pyplot as plt

def load_mesh(path: str):
    return Mesh(path)

def plot_mesh(mesh, figsize=(15,6)):
    fig, ax = plt.subplots(figsize=figsize)
    triplot(mesh, axes=ax)
    ax.set_aspect("equal")
    ax.legend(loc="center")
    return fig, ax
