import numpy as np
import math as m
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
# Functions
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

def LL_Control_point(R, B, radii):
    Control_points = []
    for b in range(B):

        theta_rot = 2 * np.pi * b / B + np.pi / 2  
        for i in range(len(radii) - 1):
            r_mid = (radii[i + 1] + radii[i]) / 2
            c = blade_chord(r_mid, R)
            beta_deg = blade_twist(r_mid, R)
            beta = m.radians(beta_deg)
            
            vec_t = [0, m.sin(beta), -m.cos(beta)]
            vec_t = Rotation(vec_t, theta_rot)
            vec_n = [m.cos(beta), 0, m.sin(beta)]
            vec_n = Rotation(vec_n, theta_rot)
            coords = [0, r_mid, 0]  # no Rotation
            coords = Rotation([0, r_mid, 0], theta_rot)
            
            Control_points.append({'coords': coords, 'chord': c, 'normal': vec_n, 'tangent': vec_t})
    return Control_points

# Generate control points for 1 blade only (blade index 0)
control_points = LL_Control_point(50, 3, [ 10,15,20,25,30,35,40,45,50])




def LL_Filaments(lam, R, B, radii, N_rot, gamma, psi_lst, a_array=None):
    if a_array is not None:
        # Use provided axial induction array
        r = np.array(radii) / R
        a = np.array(a_array)
    else:
        # Fallback: load from file
        a_data = np.loadtxt("a_vs_r.txt", skiprows=1)  # skip header
        r = a_data[:, 0]      # r/R values
        a = a_data[:, 1] 

 

    lambdas = [6, 8, 10]
    current_lambda = lam
    lambda_index = lambdas.index(current_lambda) + 1



    horseshoe_vortices = []

    for b in range(B):
        theta_rot = 2 * m.pi * b / B + m.pi / 2  # rotation angle

        for i in range(len(radii) - 1):
            r_mid = (radii[i + 1] + radii[i]) / 2

            # Use the global index for gamma
            global_idx = b * (len(radii) - 1) + i

            c = blade_chord(radii[i], R)
            beta_deg = blade_twist(radii[i], R)
            beta = m.radians(beta_deg)

            # Create list for filaments of this horseshoe vortex
            vortex_filaments = []

            # Filament VF1: Along the span at 1/4 chord
            #pos1 = Rotation([0, radii[i], 0], theta_rot)
            pos1_vf1 = [0, radii[i], 0]
            #pos2 = Rotation([0, radii[i + 1], 0], theta_rot)
            pos2_vf1 = [0, radii[i + 1], 0]
            VF1 = {'pos1': pos1_vf1, 'pos2': pos2_vf1, 'Gamma': gamma[global_idx], 'type': 'VF1'}
            vortex_filaments.append(VF1)
            
            # Filament VF2: From wake to 1/4 chord 
            #pos1 = Rotation([c * m.sin(-beta), radii[i], -c * m.cos(beta)], theta_rot)
            pos1_vf2 = [c * m.cos(-beta), radii[i], -c * m.sin(beta)]
            #pos2 = Rotation([0, radii[i], 0], theta_rot)
            pos2_vf2 = [0, radii[i], 0]
            VF2 = {'pos1': pos1_vf2, 'pos2': pos2_vf2, 'Gamma': gamma[global_idx], 'type': 'VF2'}
            vortex_filaments.append(VF2)


            # Filament VF3: From 1/4 chord to wake
            beta_next_deg = blade_twist(radii[i + 1], R)
            beta_next = m.radians(beta_next_deg)
            c_next = blade_chord(radii[i + 1], R)


            pos1_vf3 = [0, radii[i + 1], 0]
            pos2_vf3 = [c_next * m.cos(-beta_next), radii[i + 1], -c_next * m.sin(beta_next)]
            VF3 = {'pos1': pos1_vf3, 'pos2': pos2_vf3, 'Gamma': gamma[global_idx], 'type': 'VF3'}
            vortex_filaments.append(VF3)

            # VF4
            x_prev, y_prev, z_prev = pos1_vf2  # VF2 starts at the wake end

            for j in range(len(psi_lst) - 1):

                a_temp = np.interp(radii[i]/R, r, a)  # Interpolated local induction factor

                dx = (psi_lst[j+1] - psi_lst[j]) / lam * R * (1 - a_temp)

                dy = (m.cos(psi_lst[j+1]) - m.cos(psi_lst[j])) * radii[i]
                dz = (m.sin(psi_lst[j+1]) - m.sin(psi_lst[j])) * radii[i]

                x_new = x_prev + dx
                y_new = y_prev + dy
                z_new = z_prev + dz

                pos1_vf4 = [x_prev, y_prev, z_prev]
                pos2_vf4 = [x_new, y_new, z_new]

                #print(pos1_vf4)

                VF4 = {'pos1': pos1_vf4, 'pos2': pos2_vf4, 'Gamma': gamma[global_idx], 'type': 'VF4'}
                vortex_filaments.append(VF4)

                # Update for next iteration
                x_prev, y_prev, z_prev = x_new, y_new, z_new


                # VF5
            x_prev2, y_prev2, z_prev2 = pos2_vf3  # VF2 starts at the wake end

            for j in range(len(psi_lst) - 1):

                a_temp = np.interp(radii[i+1]/R, r, a)  # Interpolated local induction factor

                dx = (psi_lst[j+1] - psi_lst[j]) / lam * R * (1 - a_temp)

                #delta_t = (psi_lst[j+1] - psi_lst[j]) / omega
                #dx = delta_t * U_wake
                dy = (m.cos(psi_lst[j+1]) - m.cos(psi_lst[j])) * radii[i+1]
                dz = (m.sin(psi_lst[j+1]) - m.sin(psi_lst[j])) * radii[i+1]

                x_new2 = x_prev2 + dx
                y_new2 = y_prev2 + dy
                z_new2 = z_prev2 + dz

                
                pos1_vf5 = [x_new2, y_new2, z_new2]
                pos2_vf5 = [x_prev2, y_prev2, z_prev2]

                #print(pos1_vf4)

                VF5 = {'pos1': pos1_vf5, 'pos2': pos2_vf5, 'Gamma': gamma[global_idx], 'type': 'VF5'}
                vortex_filaments.append(VF5)

                # Update for next iteration
                x_prev2, y_prev2, z_prev2 = x_new2, y_new2, z_new2

            for j in range(len(vortex_filaments)):
                vortex_filaments[j]['pos1'] = Rotation(vortex_filaments[j]['pos1'], theta_rot)
                vortex_filaments[j]['pos2'] = Rotation(vortex_filaments[j]['pos2'], theta_rot)

            # Append this horseshoe vortex (list of filaments) to the master list
            horseshoe_vortices.append(vortex_filaments)

    return horseshoe_vortices
