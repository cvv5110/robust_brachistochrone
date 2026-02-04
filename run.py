import numpy as np
import matplotlib.pyplot as plt
import matplotlib; matplotlib.use('TkAgg')
from scipy.integrate import solve_ivp
from giuseppe import load_sol
from scipy.interpolate import CubicSpline

def dynamics(t, y, control_spline):
    theta = control_spline(t)
    dx_dt  = y[2] * np.cos(theta)
    dy_dt  = y[2] * np.sin(theta)
    dv_dt  = -gravity * np.sin(theta)
    return np.array([dx_dt, dy_dt, dv_dt])

nominal_sol     = load_sol('./nominal_solution.h5')
robust_sol      = load_sol('./robust_solution.h5')
nominal_control = CubicSpline(nominal_sol.t, nominal_sol.u[0,:])
robust_control  = CubicSpline(robust_sol.t, robust_sol.u[0,:])
gravity         = 33

# Simulate nominal solution
nominal_initial = [0, 0, 0]
nominal_sim     = solve_ivp(dynamics, [nominal_sol.t[0], nominal_sol.t[-1]], nominal_initial,
                            t_eval=nominal_sol.t, args=(nominal_control,))

# Simulate robust solution
robust_initial = [0, 0, 0]
robust_sim     = solve_ivp(dynamics, [robust_sol.t[0], robust_sol.t[-1]], robust_initial,
                           t_eval=robust_sol.t, args=(robust_control,))



print()