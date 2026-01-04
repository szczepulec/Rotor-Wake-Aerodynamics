import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import trapezoid

from Control_points_DOUBLE import LL_Control_point_DOUBLE, LL_Filaments_DOUBLE
from LL_bio_savart_DOUBLE import induced_velocities_DOUBLE
from LL_geometry import blade_chord, blade_twist, Cl_Cd_coeff


# === CONSTANTS ===
B = 3
rho = 1.225
Vo = 10.0
R = 50.0
A = np.pi * R**2
theta_p = -2

nodes = 10
dr = (R - R/5) / nodes
radii = np.linspace(12, 48, nodes) #Uniform spacing
print(radii)

#lambdas = np.arange(6, 12, 10)  # Tip-speed ratios from 6 to 10
#lambdas = [6, 8, 10]
lambdas = [6]
omega = 6 * Vo / R

tol = 1e-8
max_iter = 100000
N_rot = 5
psi_lst = np.linspace(0, 2 * np.pi * N_rot, 50)  # discretized rotation

D = 2 * R
distances = [D, 2*D, 5*D, 30*D]
#distances = [D, 2*D]

phases_deg = [0, 30, 60, 90]
#phases_deg = [0]



# === STORAGE ===
results = {}
c_thr_values = []
cp_values = []
thrust_values = []
torque_values = []
power_values = []

# === MAIN LOOP ===
for L in distances:
    for phase_deg in phases_deg:
        phase_rad = np.deg2rad(phase_deg)

        r_list, gamma_list, p_n_list, p_t_list, alpha_list, phi_list = [], [], [], [], [], []

        # Control points for both rotors
        cp_A = LL_Control_point_DOUBLE(R, B, radii, y_offset=0, theta_phase=0)
        cp_B = LL_Control_point_DOUBLE(R, B, radii, y_offset=L, theta_phase=phase_rad)
        control_points = cp_A + cp_B


        gamma = np.ones(len(control_points))
        N_cp_per_rotor = B * (len(radii) - 1)
        prev_gamma = gamma.copy()  # Store initial guess for this case
        for iteration in range(max_iter):
            # Use previous gamma as initial guess for this iteration
            if iteration == 0:
                gamma = prev_gamma.copy()


            # Vortices for both rotors
            vort_A = LL_Filaments_DOUBLE(6, R, B, radii, 1, gamma, psi_lst, y_offset=0, theta_phase=0)
            vort_B = LL_Filaments_DOUBLE(6, R, B, radii, 1, gamma, psi_lst, y_offset=L, theta_phase=phase_rad)
            horseshoe_vortices = vort_A + vort_B

            # Compute induced velocities
            u_ind, v_ind, w_ind = induced_velocities_DOUBLE(control_points, horseshoe_vortices)

            gamma_new = np.zeros_like(gamma)
            for idx, cp in enumerate(control_points):
                coords = cp['coords']
                r = np.sqrt(coords[1]**2 + coords[2]**2)

                # Axial and tangential velocity components
                V_axial = Vo + u_ind[idx]
                n_azim = np.array(cp['tangent'])
                velocity = np.array([Vo + u_ind[idx], v_ind[idx], w_ind[idx]])
                V_tan = omega * r + np.dot(velocity, n_azim)
                V_p = np.sqrt(V_axial**2 + V_tan**2)

                beta = blade_twist(r, R)
                c = blade_chord(r, R)
                phi = np.rad2deg(np.arctan2(V_axial, V_tan))
                alpha = phi - beta - theta_p
                Cl, Cd = Cl_Cd_coeff(alpha)

                gamma_new[idx] = 0.5 * c * V_p * Cl

            if np.allclose(gamma_new, gamma, rtol=tol):
                break
            gamma = gamma_new.copy()
        prev_gamma = gamma.copy()  # Save for next case
        gamma_A = gamma[:N_cp_per_rotor]
        gamma_B = gamma[N_cp_per_rotor:]


        # After convergence, compute forces and store results
        for idx, cp in enumerate(control_points):
            coords = cp['coords']
            r = np.sqrt(coords[1]**2 + coords[2]**2)
            V_axial = Vo + u_ind[idx]
            n_azim = np.array(cp['tangent'])
            velocity = np.array([Vo + u_ind[idx], v_ind[idx], w_ind[idx]])
            V_tan = omega * r + np.dot(velocity, n_azim)
            V_p = np.sqrt(V_axial**2 + V_tan**2)
            beta = blade_twist(r, R)
            c = blade_chord(r, R)
            phi = np.rad2deg(np.arctan2(V_axial, V_tan))
            alpha = phi - beta - theta_p
            Cl, Cd = Cl_Cd_coeff(alpha)
            lift = 0.5 * rho * c * V_p**2 * Cl
            drag = 0.5 * rho * c * V_p**2 * Cd
            F_azim = lift * np.sin(np.deg2rad(phi)) - drag * np.cos(np.deg2rad(phi))
            F_axial = lift * np.cos(np.deg2rad(phi)) + drag * np.sin(np.deg2rad(phi))

            # Store results (for one blade only)
            if idx < len(radii) - 1:
                r_list.append(r)
                gamma_list.append(gamma[idx])
                p_n_list.append(F_axial)
                p_t_list.append(F_azim)
                alpha_list.append(alpha)
                phi_list.append(phi)



        # === Post-process this case ===
        r_arr = np.array(r_list)
        p_n_arr = np.array(p_n_list)
        p_t_arr = np.array(p_t_list)

        print(r_arr)

        thrust = B * trapezoid(p_n_arr, r_arr)
        torque = B * trapezoid(p_t_arr * r_arr, r_arr)
        power = (6 * Vo / R) *  torque

        C_T = thrust / (0.5 * rho * A * Vo**2)
        C_P = power / (0.5 * rho * A * Vo**3)

        thrust_values.append(thrust)
        torque_values.append(torque)
        power_values.append(power)
        c_thr_values.append(C_T)
        cp_values.append(C_P)

        results[(L, phase_deg)] = {
            'r': r_arr,
            'gamma_norm': np.array(gamma_list) / (np.pi * Vo**2 / (B * (6 * Vo / R))),
            'alpha': np.array(alpha_list),
            'phi': np.array(phi_list),
            'p_n': p_n_arr,
            'p_t': p_t_arr,
            'C_T': C_T,   
            'C_P': C_P,
            'gamma_A': gamma_A,
            'gamma_B': gamma_B
        }


# Gamma difference against phase for streamtube independence
fixed_L = D  # Or 2*D, 5*D, etc.

phases = []
independence_vals = []

for (L, phase_deg), data in results.items():
    if L == fixed_L:
        gamma_A = np.array(data['gamma_A'])
        gamma_B = np.array(data['gamma_B'])

        with np.errstate(divide='ignore', invalid='ignore'):
            diff_ratio = np.abs(gamma_B - gamma_A) / np.abs(gamma_A)
            diff_ratio[np.isnan(diff_ratio)] = 0

        avg_diff = np.mean(diff_ratio)

        phases.append(phase_deg)
        independence_vals.append(avg_diff)

# Sort and plot
phases = np.array(phases)
independence_vals = np.array(independence_vals)
sort_idx = np.argsort(phases)

plt.figure(figsize=(8, 5))
plt.plot(phases[sort_idx], independence_vals[sort_idx], marker='o')
plt.xlabel("Phase Angle, [°]")
plt.ylabel(r"$\langle |\Gamma_B - \Gamma_A| / \Gamma_A \rangle$")
#plt.title(f"Streamtube Coupling vs Phase (L = {fixed_L // D}D)")
plt.grid(True)
plt.tight_layout()
plt.show()