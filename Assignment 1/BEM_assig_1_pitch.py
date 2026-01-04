import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import trapezoid
from BEM_algo_copy import BEM_algo, blade_chord, blade_twist

# Constants
B = 3  # Number of blades
rho = 1.225  # Air density (kg/m^3)
Vo = 10.0  # Freestream wind velocity (m/s)
R = 50.0  # Rotor radius (m)
A = np.pi * R**2  # Swept area

# Radial positions along the blade
nodes = 100
dr = R / nodes
radii = np.linspace(R/5 + dr, R - dr, nodes)

# Tip-speed ratios to analyze
lambdas = np.arange(6, 11, 2)  
theta_ps = np.arange(-8, 1, 0.5) 

#theta_p_fixed = -2  # Fixed pitch angle (degrees)

# Initialize arrays to store performance metrics
thrust_values = np.zeros((len(lambdas), len(theta_ps)))
c_thr_values = np.zeros((len(lambdas), len(theta_ps)))

torque_values = np.zeros((len(lambdas), len(theta_ps)))

power_values = np.zeros((len(lambdas), len(theta_ps)))
cp_values = np.zeros((len(lambdas), len(theta_ps)))

# Storage for spanwise distributions
results = {}

for li, lam in enumerate(lambdas):
    print(f"Calculating for Lambda = {lam}")

    for ti, theta_p in enumerate(theta_ps):
        print(f"  Running calculations for Theta_p = {theta_p}")
    
        p_n_values, p_t_values = [], []
        alpha_values, phi_values = [], []
        a_values, a_prime_values = [], []
        r_values = []
        
        for r in radii:
            beta = blade_twist(r, R)
            c = blade_chord(r, R)
            p_n, p_t, alpha, phi, a, a_prime, gamma = BEM_algo(lam, theta_p, r, Vo, R, B, rho, beta, c)
            
            
            p_n_values.append(p_n)
            p_t_values.append(p_t)
            alpha_values.append(np.rad2deg(alpha))
            phi_values.append(np.rad2deg(phi))
            a_values.append(a)
            a_prime_values.append(a_prime)
            r_values.append(r)
        
        # Convert lists to numpy arrays
        r_values = np.array(r_values)
        p_n_values = np.array(p_n_values)
        p_t_values = np.array(p_t_values)
        alpha_values = np.array(alpha_values)
        phi_values = np.array(phi_values)
        a_values = np.array(a_values)
        a_prime_values = np.array(a_prime_values)
        
        results[lam] = {
            "r": r_values,
            "alpha": alpha_values,
            "phi": phi_values,
            "a": a_values,
            "a_prime": a_prime_values,
            "p_n": p_n_values,
            "p_t": p_t_values
        }
    
        # Calculate thrust and power coefficients
        integral_p_n = trapezoid(p_n_values, r_values)
        thrust = B * integral_p_n #Thrust
        thrust_values[li, ti] = thrust
        c_thr_values[li, ti] = thrust / (0.5 * rho * A * Vo**2)
        
        integral_M_R = trapezoid(r_values * p_t_values, r_values)
        torque = B * integral_M_R #Torque
        torque_values[li, ti] = torque

        P = (lam * Vo / R) * B * integral_M_R # Power
        power_values[li, ti] = P
        cp_values[li, ti] = P / (0.5 * rho * A * Vo**3)

        # Print out the power produced at each combination of lambda and theta
        print("\nPower Produced at Different Tip Speed Ratios:")
        print(f"Lambda = {lam}, Theta_p = {theta_p}, Power coefficient = {cp_values[li, ti]}")





# Find the maximum C_P and its indices
max_cp = np.max(cp_values)
print(f"Cp-max = {max_cp}")

max_index = np.unravel_index(np.argmax(cp_values), cp_values.shape)
max_lambda = lambdas[max_index[0]]
print(f"lambda_max = {max_lambda}")

max_theta_p = theta_ps[max_index[1]]
print(f"thetap_max = {max_theta_p}")

cp_vmin, cp_vmax = .2, .48

# Plotting the C_P contour graph
plt.figure(figsize=(10, 8))

# Swap the meshgrid inputs to switch axes
X, Y = np.meshgrid(theta_ps, lambdas)
cp_contour = plt.contourf(X, Y, cp_values, levels=50, cmap='jet', vmin=cp_vmin, vmax=cp_vmax)  # Use cp_values min/max
plt.colorbar(cp_contour)

# Mark the maximum C_P point with a black cross
plt.scatter(max_theta_p, max_lambda, color='white', s=50, marker='x', label='Max C_P')

# Labels and Titles
plt.xlabel("Pitch Angle [deg]")  
plt.ylabel("Tip-Speed Ratio [-]") 

plt.show()