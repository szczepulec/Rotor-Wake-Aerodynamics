import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import trapezoid

from Control_points import LL_Control_point
from LL_bio_savart import induced_velocities
from LL_geometry import blade_chord, blade_twist, Cl_Cd_coeff
from BEM_algo_copy import BEM_algo

# === CONSTANTS ===
B = 3
rho = 1.225
Vo = 10.0
R = 50.0
A = np.pi * R**2
theta_p = -2

nodes = 5
dr = (R - R/5) / nodes
radii = np.linspace(12, 48, nodes) #Uniform spacing
print(radii)

lambdas = np.arange(6, 12, 10)  # Tip-speed ratios from 6 to 10
tol = 1e-8
max_iter = 100000
N_rot = 5
psi_lst = np.linspace(0, 2 * np.pi * N_rot, 50)  # discretized rotation


# === STORAGE ===
results = {}
c_thr_values = []
cp_values = []
thrust_values = []
torque_values = []
power_values = []

# === MAIN LOOP ===
# Iterate over different tip-speed ratios
for lam in lambdas:
    print(f"\n=== λ = {lam} ===")
    omega = lam * Vo / R

    # Precompute BEM axial induction for all radii
    bem_a = []
    for r in radii:
        c = blade_chord(r, R)
        beta = blade_twist(r, R)
        _, _, _, _, a, _, _ = BEM_algo(lam, theta_p, r, Vo, R, B, rho, beta, c)
        bem_a.append(a)
    bem_a = np.array(bem_a)

    r_list, gamma_list, p_n_list, p_t_list, alpha_list, phi_list = [], [], [], [], [], []

    # Generate geometry once per lambda
    control_points = LL_Control_point(R, B, radii)
    num_ctrl_pts_total = len(control_points)
    gamma = np.ones(num_ctrl_pts_total)

    prev_gamma = gamma.copy()  # Store initial guess for this lambda
    for iteration in range(max_iter):
        # Use previous gamma as initial guess for this iteration
        if iteration == 0:
            gamma = prev_gamma.copy()

        # Compute induced velocities at all control points
        u, v, w = induced_velocities(R, B, radii, lam, gamma, bem_a, N_rot, psi_lst)

        gamma_new = np.zeros_like(gamma)
        for idx, cp in enumerate(control_points):
            coords = cp['coords']
            r = np.sqrt(coords[1]**2 + coords[2]**2)

            # Axial and tangential velocity components
            V_axial = Vo + u[idx]
            n_azim = np.array(cp['tangent'])
            velocity = np.array([Vo + u[idx], v[idx], w[idx]])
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
    prev_gamma = gamma.copy()  # Save for next lambda

    # After convergence, compute forces and store results
    for idx, cp in enumerate(control_points):
        coords = cp['coords']
        r = np.sqrt(coords[1]**2 + coords[2]**2)
        V_axial = Vo + u[idx]
        n_azim = np.array(cp['tangent'])
        velocity = np.array([Vo + u[idx], v[idx], w[idx]])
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
        

    # === Post-process this λ ===
    r_arr = np.array(r_list)
    p_n_arr = np.array(p_n_list)
    p_t_arr = np.array(p_t_list)

    print(r_arr)

    thrust = B * trapezoid(p_n_arr, r_arr)
    torque = B * trapezoid(p_t_arr * r_arr, r_arr)
    power = (lam * Vo / R) *  torque

    C_T = thrust / (0.5 * rho * A * Vo**2)
    C_P = power / (0.5 * rho * A * Vo**3)

    thrust_values.append(thrust)
    torque_values.append(torque)
    power_values.append(power)
    c_thr_values.append(C_T)
    cp_values.append(C_P)

    results[lam] = {
        "r": r_arr,
        "gamma": np.array(gamma_list),
        "p_n": p_n_arr,
        "p_t": p_t_arr,
        "alpha": np.array(alpha_list),
        "phi": np.array(phi_list)
    }


bem_results = {}
bem_cp_values = []
bem_ct_values = []

bem_nodes = 100
bem_dr = (R - R/5) / bem_nodes
bem_radii = np.linspace(R/5 + bem_dr, R - bem_dr, bem_nodes)
print(bem_radii)

for lam in lambdas:

    omega = lam * Vo / R
    bem_p_n = []
    bem_p_t = []
    bem_alpha = []
    bem_phi = []
    bem_gamma = []

    for r in bem_radii:
        c = blade_chord(r, R)
        beta = blade_twist(r, R)
        p_n_bem, p_t_bem, alpha_bem, phi_bem, _, _, gamma_bem = BEM_algo(
            lam, theta_p, r, Vo, R, B, rho, beta, c
        )
        bem_p_n.append(p_n_bem)
        bem_p_t.append(p_t_bem)
        bem_alpha.append(np.rad2deg(alpha_bem))
        bem_phi.append(np.rad2deg(phi_bem))
        bem_gamma.append(gamma_bem)

    r_arr_bem = np.array(bem_radii)
    p_n_arr_bem = np.array(bem_p_n)
    p_t_arr_bem = np.array(bem_p_t)
    alpha_arr_bem = np.array(bem_alpha)
    phi_arr_bem = np.array(bem_phi)
    gamma_arr_bem = np.array(bem_gamma)

    bem_results[lam] = {
        "r_bem": r_arr_bem,
        "p_n_bem": p_n_arr_bem,
        "p_t_bem": p_t_arr_bem,
        "alpha_bem": alpha_arr_bem,
        "phi_bem": phi_arr_bem,
        "gamma_bem": gamma_arr_bem,
    }

    thrust_bem = B * trapezoid(p_n_arr_bem, r_arr_bem)
    torque_bem = B * trapezoid(p_t_arr_bem * r_arr_bem, r_arr_bem)
    power_bem = (lam * Vo / R) * torque_bem
    C_T_bem = thrust_bem / (0.5 * rho * A * Vo**2)
    C_P_bem = power_bem / (0.5 * rho * A * Vo**3)
    bem_ct_values.append(C_T_bem)
    bem_cp_values.append(C_P_bem)

    

# === Prepare figures for each quantity ===
plt.figure(figsize=(10, 5))
fig_alpha = plt.gcf()
#plt.title("Angle of Attack α vs r/R")
plt.xlabel("r/R")
plt.ylabel("α (deg)")

plt.figure(figsize=(10, 5))
fig_phi = plt.gcf()
#plt.title("Inflow Angle φ vs r/R")
plt.xlabel("r/R")
plt.ylabel("φ (deg)")

plt.figure(figsize=(10, 5))
fig_pn = plt.gcf()
#plt.title("Normal Load $p_n$ vs r/R")
plt.xlabel("r/R")
plt.ylabel("$p_n$ (N/m)")

plt.figure(figsize=(10, 5))
fig_pt = plt.gcf()
#plt.title("Tangential Load $p_t$ vs r/R")
plt.xlabel("r/R")
plt.ylabel("$p_t$ (N/m)")

plt.figure(figsize=(10, 5))
fig_gamma = plt.gcf()
#plt.title("Normalized Circulation Γ vs r/R")
plt.xlabel("r/R")
plt.ylabel("Normalized Γ")

# === Plot all lambdas on each figure ===
for lam in lambdas:
    # LL
    pts_per_blade = len(radii)
    r_R = results[lam]["r"][:pts_per_blade] / R
    alpha = results[lam]["alpha"][:pts_per_blade]
    phi = results[lam]["phi"][:pts_per_blade]
    p_n = results[lam]["p_n"][:pts_per_blade]
    p_t = results[lam]["p_t"][:pts_per_blade]
    gamma_norm = results[lam]["gamma"][:pts_per_blade] / (np.pi * Vo**2 / (B * (lam * Vo / R)))
    
    r_R_bem = bem_results[lam]["r_bem"] / R
    bem_alpha = bem_results[lam]["alpha_bem"]
    bem_phi = bem_results[lam]["phi_bem"]
    bem_p_n = bem_results[lam]["p_n_bem"]
    bem_p_t = bem_results[lam]["p_t_bem"]
    bem_gamma = bem_results[lam]["gamma_bem"] / (np.pi * Vo**2 / (B * (lam * Vo / R)))

    plt.figure(fig_alpha.number)
    plt.plot(r_R, alpha, label=f"LL α (λ={lam})")
    plt.plot(r_R_bem, bem_alpha, '--', label=f"BEM α (λ={lam})")

    plt.figure(fig_phi.number)
    plt.plot(r_R, phi, label=f"LL φ (λ={lam})")
    plt.plot(r_R_bem, bem_phi, '--', label=f"BEM φ (λ={lam})")

    plt.figure(fig_pn.number)
    plt.plot(r_R, p_n, label=f"LL $p_n$ (λ={lam})")
    plt.plot(r_R_bem, bem_p_n, '--', label=f"BEM $p_n$ (λ={lam})")

    plt.figure(fig_pt.number)
    plt.plot(r_R, p_t, label=f"LL $p_t$ (λ={lam})")
    plt.plot(r_R_bem, bem_p_t, '--', label=f"BEM $p_t$ (λ={lam})")

    plt.figure(fig_gamma.number)
    plt.plot(r_R, gamma_norm, label=f"LL Γ (λ={lam})")
    plt.plot(r_R_bem, bem_gamma, '--', label=f"BEM Γ (λ={lam})")

# === Add legends and grids to all figures ===
for fig in [fig_alpha, fig_phi, fig_pn, fig_pt, fig_gamma]:
    plt.figure(fig.number)
    plt.legend()
    plt.grid()
    plt.tight_layout()

# Cp and Ct vs lambda (unchanged)
plt.figure(figsize=(10, 5))
plt.plot(lambdas,  np.array(c_thr_values), 'o-', label="LL $C_T$")
plt.plot(lambdas,  np.array(cp_values), 'o-', label="LL $C_P$")
plt.plot(lambdas, bem_ct_values, 's--', label="BEM $C_T$")
plt.plot(lambdas, bem_cp_values, 's--', label="BEM $C_P$")
plt.xlabel("Tip-Speed Ratio (λ)")
plt.ylabel("Coefficient Value")
#plt.title("Thrust and Power Coefficients vs. Tip-Speed Ratio")
plt.legend()
plt.grid()
plt.tight_layout()

plt.show()