import numpy as np
import matplotlib
matplotlib.rcParams['text.usetex'] = False
import matplotlib.pyplot as plt
from scipy.special import j0
import os

nx, ny = 500, 500
x1 = np.linspace(-1, 1, nx)
x2 = np.linspace(-1, 1, ny)
X1, X2 = np.meshgrid(x1, x2, indexing='ij')

r = np.sqrt(X1**2 + X2**2)
U1 = j0(15 * r)

U2 = np.sin(3 * np.pi * X1) * np.sin(np.pi * X2)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

pcm1 = axes[0].pcolormesh(X1, X2, U1, cmap='plasma', shading='auto')
axes[0].set_xlabel(r'$x_1$', fontsize=14)
axes[0].set_ylabel(r'$x_2$', fontsize=14)
axes[0].set_title(r'$u = J_0(15r),\quad r = \sqrt{x_1^2 + x_2^2}$', fontsize=14)
axes[0].set_aspect('equal')
axes[0].text(0.5, -0.2, '(a)', transform=axes[0].transAxes, fontsize=16, ha='center')
fig.colorbar(pcm1, ax=axes[0], pad=0.02)

pcm2 = axes[1].pcolormesh(X1, X2, U2, cmap='plasma', shading='auto')
axes[1].set_xlabel(r'$x_1$', fontsize=14)
axes[1].set_ylabel(r'$x_2$', fontsize=14)
axes[1].set_title(r'$u = \sin(3\pi x_1)\sin(\pi x_2)$', fontsize=14)
axes[1].set_aspect('equal')
axes[1].text(0.5, -0.2, '(b)', transform=axes[1].transAxes, fontsize=16, ha='center')
fig.colorbar(pcm2, ax=axes[1], pad=0.02)

plt.tight_layout()
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'Helmholtz2D_viz.png')
plt.savefig(out, dpi=200, bbox_inches='tight', pad_inches=0.3)
print('Saved: Helmholtz2D_viz.png')
plt.show()
