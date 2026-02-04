import numpy as np
import matplotlib.pyplot as plt
import matplotlib; matplotlib.use('TkAgg')
from scipy.integrate import solve_ivp
from giuseppe import load_sol
from scipy.interpolate import CubicSpline

def dynamics(t, y, control_spline):
    x, y, v, Sx, Sy, Sv = y
    theta   = control_spline(t)
    dx_dt   = v * np.cos(theta)
    dy_dt   = v * np.sin(theta)
    dv_dt   = -gravity * np.sin(theta)
    dSx_dt  = Sv * np.cos(theta)
    dSy_dt  = Sv * np.sin(theta)
    dSv_dt  = -np.sin(theta)
    return np.array([dx_dt, dy_dt, dv_dt, dSx_dt, dSy_dt, dSv_dt])

nominal_sol     = load_sol('./nominal_solution.h5')
robust_sol      = load_sol('./robust_solution.h5')
nominal_control = CubicSpline(nominal_sol.t, nominal_sol.u[0,:])
robust_control  = CubicSpline(robust_sol.t, robust_sol.u[0,:])
gravity         = 35

Sx_0 = robust_sol.x[3,0]
Sy_0 = robust_sol.x[4,0]
Sv_0 = robust_sol.x[5,0]

# Simulate nominal solution
nominal_initial = [0, 0, 0, Sx_0, Sy_0, Sv_0]
nominal_sim     = solve_ivp(dynamics, [nominal_sol.t[0], nominal_sol.t[-1]], nominal_initial,
                            t_eval=nominal_sol.t, args=(nominal_control,), rtol=1e-5, atol=1e-5)

# Simulate robust solution
robust_initial = [0, 0, 0, Sx_0, Sy_0, Sv_0]
robust_sim     = solve_ivp(dynamics, [robust_sol.t[0], robust_sol.t[-1]], robust_initial,
                           t_eval=robust_sol.t, args=(robust_control,), atol=1e-5, rtol=1e-5)

fig_sens, ax_sens = plt.subplots(nrows=1, ncols=1, constrained_layout=True)
ax_sens.plot(nominal_sim.t, nominal_sim.y[3,:], color='k', label='Sx (Nominal)', linestyle='--')
ax_sens.plot(nominal_sim.t, nominal_sim.y[4,:], color='k', label='Sy (Nominal)', linestyle='--')
ax_sens.plot(nominal_sim.t, nominal_sim.y[5,:], color='k', label='Sv (Nominal)', linestyle='--')
ax_sens.plot(robust_sim.t, robust_sim.y[3,:], color='r', label='Sx (Robust)')
ax_sens.plot(robust_sim.t, robust_sim.y[4,:], color='r', label='Sy (Robust)')
ax_sens.plot(robust_sim.t, robust_sim.y[5,:], color='r', label='Sv (Robust)')
ax_sens.set_xlabel('Time (s)')
ax_sens.set_ylabel('Sensitivity States')
ax_sens.grid(which='both', linestyle='--', alpha=0.5)
ax_sens.legend()

fig, (ax1, ax2) = plt.subplots(nrows=2, ncols=1, constrained_layout=True)

# states
ax1.plot(nominal_sim.y[0,:], nominal_sim.y[1,:], color='k', label='Nominal')
ax1.plot(robust_sim.y[0,:], robust_sim.y[1,:], color='r', label='Robust')
ax1.plot([30.0], [-30.0], marker='x', linestyle='', color='b', markersize=10, label='Target')
ax1.grid(which='both', linestyle='--', alpha=0.5)
ax1.legend()

# controls
ax2.plot(nominal_sol.t, nominal_sol.u[0,:] * 180 / np.pi, color='k', label='Nominal')
ax2.plot(robust_sol.t, robust_sol.u[0,:] * 180 / np.pi, color='r', label='Robust')
ax2.set_xlabel('Time (s)')
ax2.set_ylabel('Control Angle (deg)')
ax2.grid(which='both', linestyle='--', alpha=0.5)
ax2.legend()

plt.show()

print()