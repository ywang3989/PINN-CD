import numpy as np
import matplotlib
matplotlib.rcParams['text.usetex'] = False
import matplotlib.pyplot as plt
from scipy.optimize import brentq
from scipy.integrate import solve_ivp
import os

# Physical parameters (same as PINNCD_Resin_Flow.ipynb)
a, b, c = 211.5, 11.80, 1.841e-12      # MPa, -, m^2
phi_s0, n = 0.327, 0.579
H_phys, mu, k0 = 6e-3, 0.1, 9.207e-13  # m, Pa.s, m^2
s0 = 0.0588                            # MPa
s0_Pa = s0 * 1e6

e0 = (1.0 - phi_s0) / phi_s0
D0 = (a * b * c * (1.0 + e0)**2) / (k0 * s0)

sigma_c, pmax, tramp, t_end = 0.0, 0.1, 30.0, 40.0   # MPa, MPa, s, s
T_hat = t_end * k0 * s0_Pa / (H_phys**2 * mu)


def D_hat(ehat):
    return D0 * ehat**(n + 1.0) / (1.0 + ehat)**(b + 3.0)


def sigma_eff_hat(ehat):
    return (a / s0) * ((1.0 / (1.0 + ehat))**b - phi_s0**b)


def pin_phys(t_phys, pmax, tramp):
    return np.where(t_phys < tramp,
                     pmax * (0.5 * np.sin(np.pi * t_phys / tramp - np.pi / 2.0) + 0.5),
                     pmax)


def t_phys_from_that(that):
    return that * H_phys**2 * mu / (k0 * s0_Pa)


def target_bc0_hat(that):
    return sigma_c / s0


def target_bc1_hat(that):
    return (pin_phys(t_phys_from_that(that), pmax, tramp) + sigma_c) / s0


def invert_sigma_eff(target):
    return brentq(lambda e: sigma_eff_hat(e) - target, 1e-10, 50.0)


# Spatial grid
Nx = 101
x_hat = np.linspace(0.0, 1.0, Nx)
dx = x_hat[1] - x_hat[0]

e_ic = invert_sigma_eff(target_bc0_hat(0.0))   # IC target == BC0 target (both sigma_c/s0)
e_int0 = np.full(Nx - 2, e_ic)


def rhs(t_hat, e_int):
    e0_bc = invert_sigma_eff(target_bc0_hat(t_hat))
    e1_bc = invert_sigma_eff(target_bc1_hat(t_hat))
    e_full = np.concatenate(([e0_bc], e_int, [e1_bc]))
    D_full = D_hat(e_full)
    D_half = 0.5 * (D_full[:-1] + D_full[1:])
    flux = D_half * np.diff(e_full) / dx
    return np.diff(flux) / dx


Nt = 100
t_eval = np.linspace(0.0, T_hat, Nt)

sol = solve_ivp(rhs, [0.0, T_hat], e_int0, method='BDF', t_eval=t_eval)
print(f'solve_ivp success: {sol.success}, message: {sol.message}')

e_field = np.empty((Nt, Nx))
for k, t_hat in enumerate(t_eval):
    e0_bc = invert_sigma_eff(target_bc0_hat(t_hat))
    e1_bc = invert_sigma_eff(target_bc1_hat(t_hat))
    e_field[k] = np.concatenate(([e0_bc], sol.y[:, k], [e1_bc]))

print(f'NaNs in e_field: {np.isnan(e_field).any()}')
print(f'e_hat range: [{e_field.min():.4f}, {e_field.max():.4f}]  (e0 = {e0:.4f})')

sigma_field = sigma_eff_hat(e_field)
print(f'sigma_eff_hat range: [{sigma_field.min():.4f}, {sigma_field.max():.4f}]')

phi_s_field = 1.0 / (1.0 + e_field)   # from e = (1-phi_s)/phi_s
print(f'phi_s range: [{phi_s_field.min():.4f}, {phi_s_field.max():.4f}]')

X_phys_mm = x_hat * H_phys * 1e3       # mm
t_phys_s = t_phys_from_that(t_eval)    # s

fig = plt.figure(figsize=(19, 6))

ax1 = fig.add_subplot(131)
pcm1 = ax1.pcolormesh(t_eval, x_hat, e_field.T, cmap='plasma',
                       vmin=e_field.min(), vmax=e_field.max(), shading='auto')
ax1.set_xlabel(r'$\hat{t}$', fontsize=16)
ax1.set_ylabel(r'$\hat{X}$', fontsize=16)
ax1.set_title(r'Void ratio $\hat{e}(\hat{X}, \hat{t})$', fontsize=18)
fig.colorbar(pcm1, ax=ax1, pad=0.02)
ax1.text(0.5, -0.22, '(a)', transform=ax1.transAxes, fontsize=18, ha='center')

ax2 = fig.add_subplot(132)
pcm2 = ax2.pcolormesh(t_eval, x_hat, sigma_field.T, cmap='plasma',
                       vmin=sigma_field.min(), vmax=sigma_field.max(), shading='auto')
ax2.set_xlabel(r'$\hat{t}$', fontsize=16)
ax2.set_ylabel(r'$\hat{X}$', fontsize=16)
ax2.set_title(r'Effective stress $\hat{\sigma}_{eff}(\hat{X}, \hat{t})$', fontsize=18)
fig.colorbar(pcm2, ax=ax2, pad=0.02)
ax2.text(0.5, -0.22, '(b)', transform=ax2.transAxes, fontsize=18, ha='center')

ax3 = fig.add_subplot(133)
pcm3 = ax3.pcolormesh(t_phys_s, X_phys_mm, phi_s_field.T, cmap='plasma',
                       vmin=phi_s_field.min(), vmax=phi_s_field.max(), shading='auto')
ax3.set_xlabel(r'$t$ (s)', fontsize=16)
ax3.set_ylabel(r'$X$ (mm)', fontsize=16)
ax3.set_title(r'FVF $\phi_s(X, t)$', fontsize=18)
fig.colorbar(pcm3, ax=ax3, pad=0.02)
ax3.text(0.5, -0.22, '(c)', transform=ax3.transAxes, fontsize=18, ha='center')

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'ResinFlow_solution_viz.png')
plt.savefig(out, dpi=200, bbox_inches='tight', pad_inches=0.5)
print('Saved: ResinFlow_solution_viz.png')
plt.show()
