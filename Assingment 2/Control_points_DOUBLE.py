import numpy as np
import math as m
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

def blade_twist(r, R):
    if r / R >= 0.2:
        return 14 * (1 - (r / R))  # degrees
    else:
        return 0

def blade_chord(r, R):
    if r / R >= 0.2:
        return 3 * (1 - (r / R)) + 1
    else:
        return 3.4

def Rotation(vec, theta_rot):
    x = vec[0]
    y = vec[1] * m.cos(theta_rot) - vec[2] * m.sin(theta_rot)
    z = vec[1] * m.sin(theta_rot) + vec[2] * m.cos(theta_rot)
    return [x, y, z]

def LL_Control_point_DOUBLE(R, B, radii, y_offset=0, theta_phase=0):
    Control_points = []
    for b in range(B):
        theta_rot = 2 * np.pi * b / B + np.pi / 2 + theta_phase
        for i in range(len(radii) - 1):
            r_mid = (radii[i + 1] + radii[i]) / 2
            c = blade_chord(r_mid, R)
            beta_deg = blade_twist(r_mid, R)
            beta = m.radians(beta_deg)

            vec_t = [0, m.sin(beta), -m.cos(beta)]
            vec_t = Rotation(vec_t, theta_rot)
            vec_n = [m.cos(beta), 0, m.sin(beta)]
            vec_n = Rotation(vec_n, theta_rot)

            coords = Rotation([0, r_mid, 0], theta_rot)
            coords = [coords[0], coords[1] + y_offset, coords[2]]
            Control_points.append({'coords': coords, 'chord': c, 'normal': vec_n, 'tangent': vec_t})
    return Control_points

def LL_Filaments_DOUBLE(lam, R, B, radii, N_rot, gamma, psi_lst,y_offset=0, theta_phase=0, a_array=None):
    if a_array is not None:
        r = np.array(radii) / R
        a = np.array(a_array)
    else:
        a_data = np.loadtxt("a_vs_r.txt", skiprows=1)
        r = a_data[:, 0]
        a = a_data[:, 1]

    horseshoe_vortices = []

    for b in range(B):
        theta_rot = 2 * np.pi * b / B + np.pi / 2 + theta_phase

        for i in range(len(radii) - 1):
            r_mid = (radii[i + 1] + radii[i]) / 2
            global_idx = b * (len(radii) - 1) + i
            c = blade_chord(radii[i], R)
            beta_deg = blade_twist(radii[i], R)
            beta = np.radians(beta_deg)

            vortex_filaments = []

            # VF1
            pos1_vf1 = [0, radii[i], 0]
            pos2_vf1 = [0, radii[i + 1], 0]
            VF1 = {'pos1': pos1_vf1, 'pos2': pos2_vf1, 'Gamma': gamma[global_idx], 'type': 'VF1'}
            vortex_filaments.append(VF1)

            # VF2
            pos1_vf2 = [c * np.cos(-beta), radii[i], -c * np.sin(beta)]
            pos2_vf2 = [0, radii[i], 0]
            VF2 = {'pos1': pos1_vf2, 'pos2': pos2_vf2, 'Gamma': gamma[global_idx], 'type': 'VF2'}
            vortex_filaments.append(VF2)

            # VF3
            beta_next_deg = blade_twist(radii[i + 1], R)
            beta_next = np.radians(beta_next_deg)
            c_next = blade_chord(radii[i + 1], R)
            pos1_vf3 = [0, radii[i + 1], 0]
            pos2_vf3 = [c_next * np.cos(-beta_next), radii[i + 1], -c_next * np.sin(beta_next)]
            VF3 = {'pos1': pos1_vf3, 'pos2': pos2_vf3, 'Gamma': gamma[global_idx], 'type': 'VF3'}
            vortex_filaments.append(VF3)

            # VF4
            x_prev, y_prev, z_prev = pos1_vf2
            for j in range(len(psi_lst) - 1):
                a_temp = np.interp(radii[i]/R, r, a)
                dx = (psi_lst[j+1] - psi_lst[j]) / lam * R * (1 - a_temp)
                dy = (np.cos(psi_lst[j+1]) - np.cos(psi_lst[j])) * radii[i]
                dz = (np.sin(psi_lst[j+1]) - np.sin(psi_lst[j])) * radii[i]

                x_new = x_prev + dx
                y_new = y_prev + dy
                z_new = z_prev + dz

                VF4 = {'pos1': [x_prev, y_prev, z_prev], 'pos2': [x_new, y_new, z_new], 'Gamma': gamma[global_idx], 'type': 'VF4'}
                vortex_filaments.append(VF4)

                x_prev, y_prev, z_prev = x_new, y_new, z_new

            # VF5
            x_prev2, y_prev2, z_prev2 = pos2_vf3
            for j in range(len(psi_lst) - 1):
                a_temp = np.interp(radii[i+1]/R, r, a)
                dx = (psi_lst[j+1] - psi_lst[j]) / lam * R * (1 - a_temp)
                dy = (np.cos(psi_lst[j+1]) - np.cos(psi_lst[j])) * radii[i+1]
                dz = (np.sin(psi_lst[j+1]) - np.sin(psi_lst[j])) * radii[i+1]

                x_new2 = x_prev2 + dx
                y_new2 = y_prev2 + dy
                z_new2 = z_prev2 + dz

                VF5 = {'pos1': [x_new2, y_new2, z_new2], 'pos2': [x_prev2, y_prev2, z_prev2], 'Gamma': gamma[global_idx], 'type': 'VF5'}
                vortex_filaments.append(VF5)

                x_prev2, y_prev2, z_prev2 = x_new2, y_new2, z_new2

            # Apply rotation (just phase + azimuth) at the end
            for filament in vortex_filaments:
                filament['pos1'] = Rotation(filament['pos1'], theta_rot)
                filament['pos2'] = Rotation(filament['pos2'], theta_rot)

            horseshoe_vortices.append(vortex_filaments)
    for vortex in horseshoe_vortices:
        for f in vortex:
            f['pos1'][1] += y_offset
            f['pos2'][1] += y_offset
    return horseshoe_vortices



# === Geometry Plotting Test ===
if __name__ == "__main__":
    R = 50
    D = 2 * R
    B = 3
    radii = [10,15,20,25,30,35,40,45,50]
    gamma_dummy = np.ones(B * (len(radii) - 1))
    psi_lst = np.linspace(0, 2 * np.pi, 50)

    distances = [D, 2*D, 5*D, 15*D]
    phases_deg = [0, 30, 60, 90]

    color_map = {'VF1': 'blue', 'VF2': 'green', 'VF3': 'red', 'VF4': 'purple', 'VF5': 'orange'}

    for L in distances:
        for phase_deg in phases_deg:
            phase_rad = np.deg2rad(phase_deg)

            cp_A = LL_Control_point_DOUBLE(R, B, radii, y_offset=0, theta_phase=0)
            cp_B = LL_Control_point_DOUBLE(R, B, radii, y_offset=L, theta_phase=phase_rad)

            vort_A = LL_Filaments_DOUBLE(6, R, B, radii, 1, gamma_dummy, psi_lst, y_offset=0, theta_phase=0)
            vort_B = LL_Filaments_DOUBLE(6, R, B, radii, 1, gamma_dummy, psi_lst, y_offset=L, theta_phase=phase_rad)

            fig = plt.figure(figsize=(12, 6))
            ax = fig.add_subplot(111, projection='3d')
            ax.set_title(f"Rotor Geometry: L = {L} m, Phase = {phase_deg}°")

            plotted_labels = set()

            for vortex in vort_A + vort_B:
                for f in vortex:
                    x = [f['pos1'][0], f['pos2'][0]]
                    y = [f['pos1'][1], f['pos2'][1]]
                    z = [f['pos1'][2], f['pos2'][2]]
                    filament_type = f.get('type', 'VF1')
                    label = filament_type if filament_type not in plotted_labels else None
                    ax.plot(x, y, z, color=color_map.get(filament_type, 'gray'), alpha=0.6, linewidth=0.8, label=label)
                    if label:
                        plotted_labels.add(filament_type)

            for pt in cp_A:
                ax.scatter(*pt['coords'], color='k', s=10)
            for pt in cp_B:
                ax.scatter(*pt['coords'], color='r', s=10)

            ax.set_xlabel("x")
            ax.set_ylabel("y (radial)")
            ax.set_zlabel("z")
            ax.legend()
            plt.show()
