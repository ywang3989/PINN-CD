import numpy as np
import matplotlib
matplotlib.rcParams['text.usetex'] = False
import matplotlib.pyplot as plt
import os

a1, a2, a3 = 4, 4, 3

def u_exact(x, y, z):
    return np.sin(a1 * np.pi * x) * np.sin(a2 * np.pi * y) * np.sin(a3 * np.pi * z)

# Dense grid so the scatter looks solid
nx, ny, nz = 50, 50, 50
x = np.linspace(-1, 1, nx)
y = np.linspace(-1, 1, ny)
z = np.linspace(-1, 1, nz)

X, Y, Z = np.meshgrid(x, y, z, indexing='ij')   # (nx, ny, nz)
U = u_exact(X, Y, Z)

x_flat = X.ravel()
y_flat = Y.ravel()
z_flat = Z.ravel()
u_flat = U.ravel()

fig = plt.figure(figsize=(7, 6))
ax = fig.add_subplot(111, projection='3d')

sc = ax.scatter(x_flat, y_flat, z_flat, c=u_flat,
                s=0.4, cmap='plasma', vmin=-1, vmax=1)

ax.set_xlabel(r'$x_1$', fontsize=14, labelpad=10)
ax.set_ylabel(r'$x_2$', fontsize=14, labelpad=10)
ax.set_zlabel(r'$x_3$', fontsize=14, labelpad=15)
ax.zaxis.set_rotate_label(False)

ticks = np.arange(-1.0, 1.01, 0.5)
ax.set_xticks(ticks)
ax.set_yticks(ticks)
ax.set_zticks(ticks)

fig.colorbar(sc, ax=ax, shrink=0.55, pad=0.1)

ax.view_init(elev=25, azim=-130)

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'Helmholtz_analytical_viz.png')
plt.savefig(out, dpi=200, bbox_inches='tight', pad_inches=0.5)
print('Saved: Helmholtz_analytical_viz.png')
plt.show()
