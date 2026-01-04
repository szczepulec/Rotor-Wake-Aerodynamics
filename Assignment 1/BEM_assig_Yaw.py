import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import trapezoid
from BEM_algo_Yaw import BEM_unsteady  # Assuming this imports the functions

import os
#os.chdir(r"C:\Users\szcze\Documents\MATLAB\Masters\Semester 2\Rotor Aerodynamics")

# Constants
B = 3  # Number of blades
rho = 1.225  # Air density (kg/m^3)
Vo = 10.0  # Freestream wind velocity (m/s)
R = 50.0  # Rotor radius (m)
A = np.pi * R**2  # Swept area

yaw_angles = [0, 15, 30]  # Yaw angles in degrees
lam = 8  # Fixed Tip Speed Ratio (λ)
theta_p_fixed = -2  # Fixed pitch angle (degrees)

# Radial positions along the blade
nodes = 100
dr = R / nodes
radii = np.linspace(R / 5 + dr, R - dr, nodes)

azimuth_angles = np.linspace(0, 2 * np.pi, 6)

# Initialize arrays to store performance metrics
thrust_values = np.zeros(len(yaw_angles))
c_thr_values = np.zeros(len(yaw_angles))

torque_values = np.zeros(len(yaw_angles))

power_values = np.zeros(len(yaw_angles))
cp_values = np.zeros(len(yaw_angles))

p_n_values = np.zeros((len(radii), len(azimuth_angles)))
p_t_values = np.zeros((len(radii), len(azimuth_angles)))
alpha_values = np.zeros((len(radii), len(azimuth_angles)))
phi_values = np.zeros((len(radii), len(azimuth_angles)))
a_values = np.zeros(len(radii))
a_prime_values = np.zeros(len(radii))
r_values = np.zeros(len(radii))

results = {}

# Main loop over yaw angles
for yi, yaw_angle in enumerate(yaw_angles):
    print(f"Calculating for yaw_angle = {yaw_angle}°")

    p_n_values = np.zeros((len(radii), len(azimuth_angles)))
    p_t_values = np.zeros((len(radii), len(azimuth_angles)))
    alpha_values = np.zeros((len(radii), len(azimuth_angles)))
    phi_values = np.zeros((len(radii), len(azimuth_angles)))
    a_values = np.zeros(len(radii))
    a_prime_values = np.zeros(len(radii))
    r_values = np.zeros(len(radii))

    # Loop over radial positions
    for ri, r in enumerate(radii):
        # Run unsteady BEM for the given radial position and retrieve performance metrics
        p_n, p_t, alpha, phi, a, a_prime = BEM_unsteady(yaw_angle, lam, theta_p_fixed, r, Vo, R, B, rho, azimuth_angles)

        # Append each result from BEM_unsteady to corresponding lists
        p_n_values[ri, :] = p_n
        p_t_values[ri, :] = p_t
        alpha_values[ri, :] = np.rad2deg(alpha)  # Make sure to convert alpha to degrees
        phi_values[ri, :] = np.rad2deg(phi)      # Same with phi
        a_values[ri] = a
        a_prime_values[ri] = a_prime
        r_values[ri] = r

    
    results[yaw_angle] = {
        "r": r_values,
        "alpha": alpha_values,
        "phi": phi_values,
        "a": a_values,
        "a_prime": a_prime_values,
        "p_n": p_n_values,
        "p_t": p_t_values
    }
    
    # Compute thrust and torque by integrating over the azimuthal positions
    integral_p_n = trapezoid(np.mean(p_n_values, axis=1), r_values)
    thrust = B * integral_p_n
    thrust_values[yi] = thrust
    
    # Adjust the reference area for yawed cases
    A_yawed = A * np.cos(np.radians(yaw_angle))
    c_thr_values[yi] = thrust / (0.5 * rho * A_yawed * Vo**2)
    
    integral_M_R = trapezoid(np.mean(r_values[:, None] * p_t_values, axis=1), r_values)
    torque = B * integral_M_R
    torque_values[yi] = torque

    P = (lam * Vo / R) * B * integral_M_R  # Power
    power_values[yi] = P
    cp_values[yi] = P / (0.5 * rho * A_yawed * Vo**3)


plt.figure(figsize=(10, 5))
plt.plot(yaw_angles, thrust_values, color="orange", linestyle="solid", label="Thrust")
plt.plot(yaw_angles, torque_values, color="green", linestyle="solid", label="Torque")
plt.xlabel("Yaw Angle (degrees)")
plt.ylabel("Force [N]/Moment [Nm]")
plt.legend()
plt.grid()
plt.title("Thrust and Torque vs. Yaw Angle")
plt.show()

plt.figure(figsize=(10, 5))
plt.plot(yaw_angles, cp_values, label="Power Coefficient Cp")
plt.xlabel("Yaw Angle (degrees)")
plt.ylabel("Power Coefficient Cp")
plt.title("Power Coefficients vs. Yaw Angle")
plt.legend()
plt.grid()
plt.show()    


azimuth_angle_0 = 0  # Azimuth angle of 0 degrees

# Create the plot
plt.figure(figsize=(8, 6))

# Loop over yaw angles to plot the p_n values for azimuth angle 0
for yaw_angle in yaw_angles:
    # Retrieve the p_n values for the given yaw angle and azimuth angle 0
    p_n_values_yaw_azimuth_0 = results[yaw_angle]["p_n"][:, 0]  # First column corresponds to azimuth angle 0
    
    # Normalize the radial positions
    radii_normalized = results[yaw_angle]["r"] / R
    
    # Plot the data
    plt.plot(radii_normalized, p_n_values_yaw_azimuth_0, label=f"Yaw Angle = {yaw_angle}°")

# Add labels and title
plt.xlabel('r/R (Normalized Radial Position)')
plt.ylabel('p_n (Normal Force Coefficient)')
plt.title('Spanwise Distribution of p_n along r/R for Azimuth Angle 0°')
plt.grid(True)
plt.legend()

# Show the plot
plt.show()

# Function to plot the polar contour plot
def plot_polar_contour(p_n_values, azimuth_angles, radii, yaw_angle, ax):
    # Normalize radial distances
    r_normalized = radii / R
    
    # Create a meshgrid for the azimuth and radial distance
    R_mesh, Azimuth_mesh = np.meshgrid(r_normalized, azimuth_angles)
    
    # Plotting the contour plot
    contour = ax.contourf(Azimuth_mesh, R_mesh, p_n_values.T, levels=np.linspace(400, 4400, 20), cmap='viridis')
    
    # Set labels and title
    ax.set_title(f'Yaw Angle: {yaw_angle}°')
    ax.set_xlabel('Azimuth Angle (rad)')
    ax.set_ylabel('Radial Distance (r/R)')
    ax.set_theta_zero_location('N')  # Set the zero azimuth to the top
    ax.set_theta_direction(-1)  # Set the azimuth direction to counter-clockwise
    fig.colorbar(contour, ax=ax, label="p_n (Power Normalized)")

# Create the subplots
fig, axes = plt.subplots(1, 3, subplot_kw={'projection': 'polar'}, figsize=(18, 6))

# Loop over the yaw angles and plot the polar contours
for yi, yaw_angle in enumerate(yaw_angles):
    # Get the p_n values for the current yaw angle
    p_n_values_yaw = results[yaw_angle]['p_n']
    
    # Plot the polar contour for the current yaw angle
    plot_polar_contour(p_n_values_yaw, azimuth_angles, radii, yaw_angle, axes[yi])

plt.tight_layout()
plt.show()


def plot_polar_contour_p_t(p_t_values, azimuth_angles, radii, yaw_angle, ax):
    # Normalize radial distances
    r_normalized = radii / R
    
    # Create a meshgrid for the azimuth and radial distance
    R_mesh, Azimuth_mesh = np.meshgrid(r_normalized, azimuth_angles)
    
    # Plotting the contour plot for p_t
    contour = ax.contourf(Azimuth_mesh, R_mesh, p_t_values.T, levels=np.linspace(0, 500, 20), cmap='viridis')
    
    # Set labels and title
    ax.set_title(f'Yaw Angle: {yaw_angle}°')
    ax.set_xlabel('Azimuth Angle (rad)')
    ax.set_ylabel('Radial Distance (r/R)')
    ax.set_theta_zero_location('N')  # Set the zero azimuth to the top
    ax.set_theta_direction(-1)  # Set the azimuth direction to counter-clockwise
    fig.colorbar(contour, ax=ax, label="p_t (Tangential Force Coefficient)")

# Create the subplots for p_t
fig, axes = plt.subplots(1, 3, subplot_kw={'projection': 'polar'}, figsize=(18, 6))

# Loop over the yaw angles and plot the polar contours for p_t
for yi, yaw_angle in enumerate(yaw_angles):
    # Get the p_t values for the current yaw angle
    p_t_values_yaw = results[yaw_angle]['p_t']
    
    # Plot the polar contour for p_t values
    plot_polar_contour_p_t(p_t_values_yaw, azimuth_angles, radii, yaw_angle, axes[yi])

plt.tight_layout()
plt.show()


# Function to plot the polar contour plot for axial induction factor (a)
def plot_polar_contour_a(a_values, azimuth_angles, radii, yaw_angle, ax):
    # Normalize radial distances
    r_normalized = radii / R
    
    # Create a meshgrid for the azimuth and radial distance
    Azimuth_mesh, R_mesh = np.meshgrid(azimuth_angles, r_normalized)
    
    # Reshape a_values to match the grid shape (len(radii), len(azimuth_angles))
    a_values_reshaped = np.tile(a_values, (len(azimuth_angles), 1)).T
    
    # Plotting the contour plot for axial induction factor (a)
    contour = ax.contourf(Azimuth_mesh, R_mesh, a_values_reshaped, levels=np.linspace(0.2, 0.6, 20), cmap='YlGnBu')
    
    # Set labels and title
    ax.set_title(f'Yaw Angle: {yaw_angle}°')
    ax.set_xlabel('Azimuth Angle (rad)')
    ax.set_ylabel('Radial Distance (r/R)')
    ax.set_theta_zero_location('N')  # Set the zero azimuth to the top
    ax.set_theta_direction(-1)  # Set the azimuth direction to counter-clockwise
    fig.colorbar(contour, ax=ax, label="a (Axial Induction Factor)")

# Create the subplots for axial and azimuthal induction factors
fig, axes = plt.subplots(1, 3, subplot_kw={'projection': 'polar'}, figsize=(18, 6))

# Loop over the yaw angles and plot the polar contours for axial induction factor (a)
for yi, yaw_angle in enumerate(yaw_angles):
    # Get the a (axial induction factor) and a' (azimuthal induction factor) values for the current yaw angle
    a_values_yaw = results[yaw_angle]['a']
    a_prime_values_yaw = results[yaw_angle]['a_prime']
    
    # Plot the polar contour for a (axial induction factor)
    plot_polar_contour_a(a_values_yaw, azimuth_angles, radii, yaw_angle, axes[yi])

plt.tight_layout()
plt.show()



# Function to plot the polar contour plot for azimuthal induction factor (a')
def plot_polar_contour_a_prime(a_prime_values, azimuth_angles, radii, yaw_angle, ax):
    # Normalize radial distances
    r_normalized = radii / R
    
    # Create a meshgrid for the azimuth and radial distance
    Azimuth_mesh, R_mesh = np.meshgrid(azimuth_angles, r_normalized)
    
    # Reshape a_prime_values to match the grid shape (len(radii), len(azimuth_angles))
    a_prime_values_reshaped = np.tile(a_prime_values, (len(azimuth_angles), 1)).T
    
    # Plotting the contour plot for azimuthal induction factor (a')
    contour = ax.contourf(Azimuth_mesh, R_mesh, a_prime_values_reshaped, levels=np.linspace(0, 0.09, 20), cmap='YlGnBu')
    
    # Set labels and title
    ax.set_title(f'Yaw Angle: {yaw_angle}°')
    ax.set_xlabel('Azimuth Angle (rad)')
    ax.set_ylabel('Radial Distance (r/R)')
    ax.set_theta_zero_location('N')  # Set the zero azimuth to the top
    ax.set_theta_direction(-1)  # Set the azimuth direction to counter-clockwise
    fig.colorbar(contour, ax=ax, label="a' (Azimuthal Induction Factor)")

# Create the subplots for axial and azimuthal induction factors
fig, axes = plt.subplots(1, 3, subplot_kw={'projection': 'polar'}, figsize=(18, 6))

# Loop over the yaw angles and plot the polar contours for axial induction factor (a)
for yi, yaw_angle in enumerate(yaw_angles):
    # Get the a (axial induction factor) and a' (azimuthal induction factor) values for the current yaw angle
    a_values_yaw = results[yaw_angle]['a']
    a_prime_values_yaw = results[yaw_angle]['a_prime']
    
    # Plot the polar contour for a' (azimuthal induction factor)
    plot_polar_contour_a_prime(a_prime_values_yaw, azimuth_angles, radii, yaw_angle, axes[yi])

plt.tight_layout()
plt.show()





# Function to plot the polar contour plot for angle of attack (alpha)
def plot_polar_contour_alpha(alpha_values, azimuth_angles, radii, yaw_angle, ax):
    # Normalize radial distances
    r_normalized = radii / R
    
    # Create a meshgrid for the azimuth and radial distance
    R_mesh, Azimuth_mesh = np.meshgrid(r_normalized, azimuth_angles)
    
    # Plotting the contour plot for angle of attack (alpha)
    contour = ax.contourf(Azimuth_mesh, R_mesh, alpha_values.T, levels=np.linspace(2.2, 9, 20), cmap='plasma')
    
    # Set labels and title
    ax.set_title(f'Yaw Angle: {yaw_angle}°')
    ax.set_xlabel('Azimuth Angle (rad)')
    ax.set_ylabel('Radial Distance (r/R)')
    ax.set_theta_zero_location('N')  # Set the zero azimuth to the top
    ax.set_theta_direction(-1)  # Set the azimuth direction to counter-clockwise
    fig.colorbar(contour, ax=ax, label="α (Angle of Attack)")

    # Create the subplots for angle of attack (alpha) and inflow angle (phi)
fig, axes = plt.subplots(1, 3, subplot_kw={'projection': 'polar'}, figsize=(18, 6))

# Loop over the yaw angles and plot the polar contours for angle of attack (alpha) and inflow angle (phi)
for yi, yaw_angle in enumerate(yaw_angles):
    # Get the alpha (angle of attack) and phi (inflow angle) values for the current yaw angle
    alpha_values_yaw = results[yaw_angle]['alpha']
    phi_values_yaw = results[yaw_angle]['phi']
    
    # Plot the polar contour for alpha (angle of attack)
    plot_polar_contour_alpha(alpha_values_yaw, azimuth_angles, radii, yaw_angle, axes[yi])

plt.tight_layout()
plt.show()

# Function to plot the polar contour plot for inflow angle (phi)
def plot_polar_contour_phi(phi_values, azimuth_angles, radii, yaw_angle, ax):
    # Normalize radial distances
    r_normalized = radii / R
    
    # Create a meshgrid for the azimuth and radial distance
    R_mesh, Azimuth_mesh = np.meshgrid(r_normalized, azimuth_angles)
    
    # Plotting the contour plot for inflow angle (phi)
    contour = ax.contourf(Azimuth_mesh, R_mesh, phi_values.T, levels=np.linspace(0.5, 18, 20), cmap='plasma')
    
    # Set labels and title
    ax.set_title(f'Yaw Angle: {yaw_angle}°')
    ax.set_xlabel('Azimuth Angle (rad)')
    ax.set_ylabel('Radial Distance (r/R)')
    ax.set_theta_zero_location('N')  # Set the zero azimuth to the top
    ax.set_theta_direction(-1)  # Set the azimuth direction to counter-clockwise
    fig.colorbar(contour, ax=ax, label="φ (Inflow Angle)")

# Create the subplots for angle of attack (alpha) and inflow angle (phi)
fig, axes = plt.subplots(1, 3, subplot_kw={'projection': 'polar'}, figsize=(18, 6))

# Loop over the yaw angles and plot the polar contours for angle of attack (alpha) and inflow angle (phi)
for yi, yaw_angle in enumerate(yaw_angles):
    # Get the alpha (angle of attack) and phi (inflow angle) values for the current yaw angle
    alpha_values_yaw = results[yaw_angle]['alpha']
    phi_values_yaw = results[yaw_angle]['phi']
    
    # Plot the polar contour for phi (inflow angle)
    plot_polar_contour_phi(phi_values_yaw, azimuth_angles, radii, yaw_angle, axes[yi])

plt.tight_layout()
plt.show()

