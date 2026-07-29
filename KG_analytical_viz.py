import numpy as np
import matplotlib
matplotlib.rcParams['text.usetex'] = False
import matplotlib.pyplot as plt
import os

def u_exact(t, x, y):
    return (x + y) * np.cos(2 * t) + x * y * np.sin(2 * t)

# Dense grid so the scatter looks solid
nt, nx, ny = 100, 40, 40
t = np.linspace(0, 10, nt)
x = np.linspace(-1, 1, nx)
y = np.linspace(-1, 1, ny)

T, X, Y = np.meshgrid(t, x, y, indexing='ij')   # (nt, nx, ny)
U = u_exact(T, X, Y)

t_flat = T.ravel()
x_flat = X.ravel()
y_flat = Y.ravel()
u_flat = U.ravel()

fig = plt.figure(figsize=(7, 6))
ax = fig.add_subplot(111, projection='3d')

sc = ax.scatter(t_flat, x_flat, y_flat, c=u_flat,
                s=0.4, cmap='plasma', vmin=-2, vmax=2)

ax.set_xlabel(r'$t$', fontsize=14, labelpad=10)
ax.set_ylabel(r'$x_1$', fontsize=14, labelpad=10)
ax.set_zlabel(r'$x_2$', fontsize=14, labelpad=15)
ax.zaxis.set_rotate_label(False)

ticks = np.arange(-1.0, 1.01, 0.5)
ax.set_yticks(ticks)
ax.set_zticks(ticks)
#ax.set_title(r'$U(x, t)$', fontsize=20)

fig.colorbar(sc, ax=ax, shrink=0.55, pad=0.1)

ax.view_init(elev=25, azim=-130)

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'KG_analytical_viz.png')
plt.savefig(out, dpi=200, bbox_inches='tight', pad_inches=0.5)
print('Saved: KG_analytical_viz.png')
plt.show()
