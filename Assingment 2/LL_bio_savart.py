import numpy as np
from LL_geometry import Cl_Cd_coeff, blade_twist, blade_chord
from Control_points import LL_Filaments, LL_Control_point

def biot_savart_velocity(x1, x2, xp, gamma):

    X1 = np.array(x1)
    X2 = np.array(x2)
    XP = np.array(xp)

    # Components
    R1 = np.linalg.norm(XP - X1)
    R2 = np.linalg.norm(XP - X2)

    R1_2x = (XP[1] - X1[1]) * (XP[2] - X2[2]) - (XP[2] - X1[2]) * (XP[1] - X2[1])
    R1_2y = -(XP[0] - X1[0]) * (XP[2] - X2[2]) + (XP[2] - X1[2]) * (XP[0] - X2[0])
    R1_2z = (XP[0] - X1[0]) * (XP[1] - X2[1]) - (XP[1] - X1[1]) * (XP[0] - X2[0])
    R1_2agr = R1_2x**2 + R1_2y**2 + R1_2z**2

    R0_1 = (X2[0] - X1[0]) * (XP[0] - X1[0]) + \
           (X2[1] - X1[1]) * (XP[1] - X1[1]) + \
           (X2[2] - X1[2]) * (XP[2] - X1[2])

    R0_2 = (X2[0] - X1[0]) * (XP[0] - X2[0]) + \
           (X2[1] - X1[1]) * (XP[1] - X2[1]) + \
           (X2[2] - X1[2]) * (XP[2] - X2[2])

    # Avoid division by zero
    if R1_2agr < 1e-10 or R1 < 1e-10 or R2 < 1e-10:
        return (0.0, 0.0, 0.0)

    K = gamma / (4 * np.pi * R1_2agr) * (R0_1 / R1 - R0_2 / R2)

    u_bs = K * R1_2x
    v_bs = K * R1_2y
    w_bs = K * R1_2z

    return u_bs, v_bs, w_bs

def induced_velocities(R, B, radii, lam, gamma, bem_a, N_rot, psi_lst):

    Control_points = LL_Control_point(R, B, radii)
    Horseshoe_vortices = LL_Filaments(lam, R, B, radii, N_rot, gamma, psi_lst, a_array=bem_a)

    N_pts = len(Control_points)
    N_hs = len(Horseshoe_vortices)

    # Initialize total induced velocity arrays
    u_ind = np.zeros(N_pts)
    v_ind = np.zeros(N_pts)
    w_ind = np.zeros(N_pts)

    # For each control point, sum the induced velocity from all horseshoe vortices (all filaments)
    for i, cp in enumerate(Control_points):
        coords = cp['coords']
        for j, hs_vortex in enumerate(Horseshoe_vortices):
            for filament in hs_vortex:
                u, v, w = biot_savart_velocity(filament['pos1'], filament['pos2'], coords, filament['Gamma'])
                u_ind[i] += u
                v_ind[i] += v
                w_ind[i] += w

    return u_ind, v_ind, w_ind