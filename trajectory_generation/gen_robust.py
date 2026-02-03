from giuseppe.continuation import ContinuationHandler
from giuseppe.guess_generation import auto_guess
from giuseppe.numeric_solvers import SciPySolver
from giuseppe.problems.input import StrInputProb
import os
from giuseppe.problems.symbolic import SymDual
from giuseppe.utils import Timer
from giuseppe import SolutionSet, load_sol_set
import numpy as np

ocp = StrInputProb()
ocp.set_independent('t')

# dynamics
ocp.add_state('x', 'v*cos(theta)')
ocp.add_state('y', 'v*sin(theta)')
ocp.add_state('v', '-g*sin(theta)')
ocp.add_state('Sx', 'Sv * cos(theta)')
ocp.add_state('Sy', 'Sv * sin(theta)')
ocp.add_state('Sv', '-sin(theta)')

# control
ocp.add_control('theta')

# parameters
ocp.add_constant('g', 32.2)

# initial conditions
ocp.add_constant('x_0', 0)
ocp.add_constant('y_0', 0)
ocp.add_constant('v_0', 0)

# terminal conditions
ocp.add_constant('x_f', 1)
ocp.add_constant('y_f', -1)
ocp.add_constant('Sx_f', 0)
ocp.add_constant('Sy_f', 0)
ocp.add_constant('Sv_f', 0)

# set cost
ocp.set_cost('0', '1', '0')

# set constraints
ocp.add_constraint('initial', 't')
ocp.add_constraint('initial', 'x - x_0')
ocp.add_constraint('initial', 'y - y_0')
ocp.add_constraint('initial', 'v - v_0')
ocp.add_constraint('terminal', 'x - x_f')
ocp.add_constraint('terminal', 'y - y_f')
ocp.add_constraint('terminal', 'Sx - Sx_f')
ocp.add_constraint('terminal', 'Sy - Sy_f')
ocp.add_constraint('terminal', 'Sv - Sv_f')

# set solvers
comp_dual  = SymDual(ocp, control_method='algebraic')
num_solver = SciPySolver(comp_dual, tol=1e-5, bc_tol=1e-5)
guess      = auto_guess(comp_dual, u=-45 / 180 * np.pi)
cont       = ContinuationHandler(num_solver, guess)
cont.add_linear_series(500, {'x_f': 30.0, 'y_f': -30.0, 'Sx_f': 0.0, 'Sy_f': 0.0, 'Sv_f': 0.0})
sol_set    = cont.run_continuation()
sol        = sol_set[-1]

sol.save(f'./robust_solution.h5')

print()