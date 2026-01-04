import numpy as np
import matplotlib.pyplot as plt
from BEM_algo_tip_correction import BEM_algo, blade_chord, blade_twist

import os
os.chdir(r"C:\Users\szcze\Documents\MATLAB\Masters\Semester 2\Rotor Aerodynamics")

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

# Tip-speed ratios
lambdas = [6, 8, 10]
colors = ["blue", "red", "green"]  # Color per TSR

theta_p_fixed = -2  # Fixed pitch angle (degrees)

# Correction Scenarios
scenarios = {
    "Without Tip loss correction": {"tip_correction": False, "root_correction": True, "glauert_correction": True},
    "With Tip loss correction": {"tip_correction": True, "root_correction": True, "glauert_correction": True},
}

# Storage for results: results[scenario][lambda] = dict of p_n, p_t, r
results = {scenario: {} for scenario in scenarios}

# Run BEM for all scenarios and lambdas
for scenario_name, correction_flags in scenarios.items():
    print(f"\nProcessing Scenario: {scenario_name}")

    for lam in lambdas:
        p_n_spanwise = []
        p_t_spanwise = []

        for r in radii:
            beta = blade_twist(r, R)
            c = blade_chord(r, R)

            p_n, p_t, alpha, phi, a, a_prime, gamma = BEM_algo(
                lam, theta_p_fixed, r, Vo, R, B, rho, beta, c,
                tip_correction=correction_flags["tip_correction"],
                root_correction=correction_flags["root_correction"],
                glauert_correction=correction_flags["glauert_correction"]
            )

            p_n_spanwise.append(p_n)
            p_t_spanwise.append(p_t)

        results[scenario_name][lam] = {
            "r": radii,
            "p_n": p_n_spanwise,
            "p_t": p_t_spanwise
        }

# ---- Plot p_n (normal force) spanwise distribution ----
plt.figure(figsize=(10, 5))
for i, lam in enumerate(lambdas):
    for scenario_name in scenarios:
        r_R = results[scenario_name][lam]["r"] / R
        p_n_vals = results[scenario_name][lam]["p_n"]
        linestyle = "solid" if scenario_name == "Without Tip loss correction" else "dashed"
        label = f"λ={lam}, {scenario_name}"
        plt.plot(r_R, p_n_vals, label=label, color=colors[i], linestyle=linestyle)

plt.xlabel("r/R")
plt.ylabel("Normal Force per Unit Length (p_n) [N/m]")
#plt.title("Spanwise Normal Force Distribution (p_n)")
plt.grid(True)
plt.legend()


# ---- Plot p_t (tangential force) spanwise distribution ----
plt.figure(figsize=(10, 5))
for i, lam in enumerate(lambdas):
    for scenario_name in scenarios:
        r_R = results[scenario_name][lam]["r"] / R
        p_t_vals = results[scenario_name][lam]["p_t"]
        linestyle = "solid" if scenario_name == "Without Tip loss correction" else "dashed"
        label = f"λ={lam}, {scenario_name}"
        plt.plot(r_R, p_t_vals, label=label, color=colors[i], linestyle=linestyle)

plt.xlabel("r/R")
plt.ylabel("Tangential Force per Unit Length (p_t) [N/m]")
#plt.title("Spanwise Tangential Force Distribution (p_t)")
plt.grid(True)
plt.legend()
plt.show()



"""
for li, lam in enumerate(lambdas):
    print(f"Calculating for Lambda = {lam}")
    
    p_n_values, p_t_values = [], []
    alpha_values, phi_values = [], []
    a_values, a_prime_values = [], []
    r_values, gamma_values = [], []
    
    for r in radii:
        beta = blade_twist(r, R)
        c = blade_chord(r, R)
        
        p_n, p_t, alpha, phi, a, a_prime, gamma = BEM_algo(lam, theta_p_fixed, r, Vo, R, B, rho, beta, c)

        p_n_values.append(p_n)
        p_t_values.append(p_t)
        alpha_values.append(np.rad2deg(alpha))
        phi_values.append(np.rad2deg(phi))
        a_values.append(a)
        a_prime_values.append(a_prime)
        gamma_values.append(gamma)
        r_values.append(r)
    
    # Convert lists to numpy arrays
    r_values = np.array(r_values)
    p_n_values = np.array(p_n_values)
    p_t_values = np.array(p_t_values)
    alpha_values = np.array(alpha_values)
    phi_values = np.array(phi_values)
    a_values = np.array(a_values)
    a_prime_values = np.array(a_prime_values)
    gamma_values = np.array(gamma_values)
    
    results[lam] = {
        "r": r_values,
        "alpha": alpha_values,
        "phi": phi_values,
        "a": a_values,
        "a_prime": a_prime_values,
        "p_n": p_n_values,
        "p_t": p_t_values,
        "gamma": gamma_values
    }
    
    # Calculate thrust and power coefficients
    integral_p_n = trapezoid(p_n_values, r_values)
    thrust = B * integral_p_n #Thrust
    thrust_values[li] = thrust
    c_thr_values[li] = thrust / (0.5 * rho * A * Vo**2)
    
    integral_M_R = trapezoid(r_values * p_t_values, r_values)
    torque = B * integral_M_R #Torque
    torque_values[li] = torque

    P = (lam * Vo / R) * B * integral_M_R # Power
    power_values[li] = P
    cp_values[li] = P / (0.5 * rho * A * Vo**3)
"""



"""

# Plotting stagnation pressure at various locations
plt.figure(figsize=(10, 6))

for lam in lambdas:
    p_n = results[lam]["p_n"]  # Normal pressure along the blade
    r = results[lam]["r"]

    # Stagnation pressure at the rotor (upwind and downwind sides)
    p_upwind = 0.5 * rho * (Vo - r * p_n) ** 2  # Approximation of velocity reduction on the upwind side
    p_downwind = 0.5 * rho * (Vo + r * p_n) ** 2  # Approximation of velocity increase on the downwind side

    # Plot stagnation pressures at four locations
    plt.plot(r, stagnation_pressure_upwind * np.ones_like(r), label=f'Upwind (λ={lam})', linestyle='--')
    plt.plot(r, p_upwind, label=f'At Rotor (Upwind) (λ={lam})', linestyle='-')
    plt.plot(r, p_downwind, label=f'At Rotor (Downwind) (λ={lam})', linestyle='-.')
    plt.plot(r, stagnation_pressure_downwind * np.ones_like(r), label=f'Downwind (λ={lam})', linestyle=':')

plt.xlabel('Radial Distance (m)')
plt.ylabel('Stagnation Pressure (Pa)')
plt.title('Distribution of Stagnation Pressure Along the Rotor Span at Various Locations')
plt.legend()
plt.grid(True)
plt.show()    


# Print out the power produced at each combination of lambda and the fixed theta
print("\nPower Produced at Different Tip Speed Ratios:")
for li, lam in enumerate(lambdas):
    print(f"Lambda = {lam}, Theta_p = {theta_p_fixed}, Power coefficient = {cp_values[li]}")

tsr_values = [6, 8, 10]  # Example TSRs
colors = ["blue", "red", "green"]  # Colors for each TSR

# Spanwise distributions for different TSRs
plt.figure(figsize=(10, 5))
for i, lam in enumerate(tsr_values):
    r_R = results[lam]["r"] / R
    plt.plot(r_R, results[lam]["alpha"], label=f"α (λ={lam})", color=colors[i], linestyle="solid")
    plt.plot(r_R, results[lam]["phi"], label=f"φ (λ={lam})", color=colors[i], linestyle="dashed")
plt.xlabel("r/R")
plt.ylabel("Angle (degrees)")
plt.legend()
plt.grid()
plt.show()

# Induction factors
plt.figure(figsize=(10, 5))
for i, lam in enumerate(tsr_values):
    r_R = results[lam]["r"] / R
    plt.plot(r_R, results[lam]["a"], label=f"a (λ={lam})", color=colors[i], linestyle="solid")
    plt.plot(r_R, results[lam]["a_prime"], label=f"a' (λ={lam})", color=colors[i], linestyle="dashed")
plt.xlabel("r/R")
plt.ylabel("Induction Factors")
plt.legend()
plt.grid()
plt.show()

# Spanwise loading
plt.figure(figsize=(10, 5))
for i, lam in enumerate(tsr_values):
    r_R = results[lam]["r"] / R
    plt.plot(r_R, results[lam]["p_n"], label=f"p_n (λ={lam})", color=colors[i], linestyle="solid")
    plt.plot(r_R, results[lam]["p_t"], label=f"p_t (λ={lam})", color=colors[i], linestyle="dashed")
plt.xlabel("r/R")
plt.ylabel("Force per Unit Length (N/m)")
plt.legend()
plt.grid()
plt.show()

# Circulation distribution
plt.figure(figsize=(10, 5))
for i, lam in enumerate(tsr_values):
    r_R = results[lam]["r"] / R
    plt.plot(r_R, results[lam]["gamma"] / (np.pi * Vo**2 / (B * (lam * Vo / R))),
             label=f"Γ (λ={lam})", color=colors[i], linestyle="solid")
plt.xlabel("r/R")
plt.ylabel("Circulation")
plt.legend()
plt.grid()
plt.show()



import matplotlib.pyplot as plt

# Assuming 'lambdas', 'thrust_values', and 'torque_values' are already defined

# Define specific points (assuming 3 points are required)
lambdas_points = [lambdas[0], lambdas[1], lambdas[2]]  # Replace with actual points
thrust_points = [thrust_values[0], thrust_values[1], thrust_values[2]]  # Replace with actual points
torque_points = [torque_values[0], torque_values[1], torque_values[2]]  # Replace with actual points

# Plot the original curves
plt.figure(figsize=(10, 5))
plt.plot(lambdas, thrust_values, color="orange", linestyle="solid", label="Thrust")
plt.plot(lambdas, torque_values, color="green", linestyle="solid", label="Torque")

# Set x-axis limits from 5 to 11
plt.xlim(5, 11)

# Add labels and title
plt.xlabel("Tip-Speed Ratio (λ)")
plt.ylabel("Force [N]/Moment [Nm]")
plt.legend()
plt.grid()
plt.show()

plt.figure(figsize=(10, 5))
plt.plot(lambdas, cp_values, label="Power coefficient")
plt.xlabel("Tip-Speed Ratio (λ)")
plt.ylabel("Power Coefficient Cp")
plt.title("Power Coefficients vs. Tip-Speed Ratio")
plt.legend()
plt.grid()
plt.show()
"""