from giuseppe import load_sol
import matplotlib.pyplot as plt
import matplotlib; matplotlib.use('TkAgg')

nominal_sol = load_sol('./nominal_solution.h5')
robust_sol  = load_sol('./robust_solution.h5')

print()