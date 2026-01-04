import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import trapezoid
from BEM_algo_copy import BEM_algo, blade_chord, blade_twist

import os
os.chdir(r"C:\Users\szcze\Documents\MATLAB\Masters\Semester 2\Rotor Aerodynamics")


# Constants
B = 3  # Number of blades
rho = 1.225  # Air density (kg/m^3)
Vo = 10.0  # Freestream wind velocity (m/s)
R = 50.0  # Rotor radius (m)
A = np.pi * R**2  # Swept area

# Range of nodes to analyze
node_counts = np.arange(10, 550, 50)

def compute_thrust(node_counts, cosine_spacing=False):
    thrust_values = []
    theta_p_fixed = -2  # Fixed pitch angle (degrees)
    lam = 8  # Fixed tip-speed ratio for comparison
    
    total_nodes = len(node_counts)
    
    for i, nodes in enumerate(node_counts):
        print(f"Progress: {i+1}/{total_nodes} nodes processed...")
        dr = R / nodes
        if cosine_spacing:
            #radii = np.cos(np.linspace(R/5 , np.pi / 2, nodes))[1::-1]
            radii = R / 5 + (R - R / 5) * (np.cos(np.linspace(np.pi / 2, 0 , nodes)))
            radii = radii[1:-1:1]
            print(radii)
        
        else:
            radii = np.linspace(R/5, R, nodes)
            radii = radii[1:-1:1]
            print(radii)
        
        r_values, p_n_values = [], []
        
        for r in radii:
            beta = blade_twist(r, R)
            c = blade_chord(r, R)
            p_n, _, _, _, _, _, _ = BEM_algo(lam, theta_p_fixed, r, Vo, R, B, rho, beta, c)
            
            p_n_values.append(p_n)
            r_values.append(r)
        
        integral_p_n = trapezoid(p_n_values, r_values)
        thrust = B * integral_p_n
        thrust_values.append(thrust)
        
        print(thrust_values)
    
    return thrust_values

# Compute thrust for both spacing methods
thrust_uniform = compute_thrust(node_counts, cosine_spacing=False)
thrust_cosine = compute_thrust(node_counts, cosine_spacing=True)

# Plot results
plt.figure(figsize=(10, 5))
plt.plot(node_counts, thrust_uniform, label="Uniform Spacing", marker='o')
plt.plot(node_counts, thrust_cosine, label="Cosine Spacing", marker='s')
plt.xlabel("Number of Nodes")
plt.ylabel("Total Thrust (N)")
plt.title("Total Thrust vs. Number of Nodes")
plt.legend()
plt.grid()
plt.show()
