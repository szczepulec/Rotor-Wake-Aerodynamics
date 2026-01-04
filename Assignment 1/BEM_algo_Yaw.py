import numpy as np
from scipy.integrate import trapezoid
from scipy.interpolate import interp1d

def blade_twist(r, R):
    return 14 * (1 - (r / R)) if r / R >= 0.2 else 0

def blade_chord(r, R):
    return (3 * (1 - (r / R)) + 1) if r / R >= 0.2 else 3.4

def Cl_Cd_coeff(alpha):
    data = np.loadtxt("airfoildata.txt")
    alphas, Cl_values, Cd_values = data[:, 0], data[:, 1], data[:, 2]
    Cl_interp = interp1d(alphas, Cl_values, kind='linear', fill_value='extrapolate')
    Cd_interp = interp1d(alphas, Cd_values, kind='linear', fill_value='extrapolate')
    return Cl_interp(alpha), Cd_interp(alpha)

def glauert_yaw_correction(a, U0, r, R, chi, psi,yaw_angle):
    uz_0 = a * U0
    Ft = r / (2 * R)
    uz = uz_0 * (1 + 2 * Ft * np.tan(chi / 2) * np.cos(psi))
    uz = U0*(1-a)*np.cos(yaw_angle)*(1 - 2 * Ft * np.tan(chi / 2) * np.cos(psi-np.pi/2))
    return uz

def compute_induction_factor(lam, theta_p, r, Vo, R, B, rho):
    """ Compute axial induction factor without yaw at r/R ≈ 0.7 """
    omega = lam * Vo / R
    theta_p = np.deg2rad(theta_p)
    beta = np.deg2rad(blade_twist(r, R))
    c = blade_chord(r, R)
    
    a_n, a_prime_n = 0, 0
    f, max_iterations, epsilon = 0.1, 100, 1e-8
    
    for _ in range(max_iterations):
        phi = np.arctan(((1 - a_n) * Vo) / ((1 + a_prime_n) * omega * r))
        alpha = np.rad2deg(phi - (theta_p + beta))
        Cl, Cd = Cl_Cd_coeff(alpha)
        
        Ct = Cl * np.sin(phi) - Cd * np.cos(phi)
        Cn = Cl * np.cos(phi) + Cd * np.sin(phi)
        sigma = (B * c) / (2 * np.pi * r)
        
        F_tip = (2 / np.pi) * np.arccos(np.exp(- (B / 2) * ((R - r) / (r * np.sin(abs(phi))))))
        F_root = (2 / np.pi) * np.arccos(np.exp(- (B / 2) * ((r - (0.2 * R)) / (r * np.sin(abs(phi))))))
        F = F_tip * F_root
        
        dCT = ((1 - a_n)**2 * Cn * sigma) / (F * np.sin(phi)**2)
        a_new = f * (dCT / (4 * (1 - a_n))) + (1 - f) * a_n
        a_prime_new = f * (sigma * Ct * (1 + a_prime_n) / (4 * F * np.sin(phi) * np.cos(phi))) + (1 - f) * a_prime_n

        if np.abs(a_new - a_n) < epsilon and np.abs(a_prime_new - a_prime_n) < epsilon:
            break
        a_n, a_prime_n = a_new, a_prime_new
    
    return a_n

def BEM_unsteady(yaw_angle, lam, theta_p, r, Vo, R, B, rho, azimuth_angles):
    omega = lam * Vo / R
    yaw_angle = np.deg2rad(yaw_angle)
    theta_p = np.deg2rad(theta_p)
    
    beta = np.deg2rad(blade_twist(r, R))
    c = blade_chord(r, R)

    f, max_iterations, epsilon = 0.1, 100, 1e-8

    r_bar = 0.7 * R
    a_bar = compute_induction_factor(lam, theta_p, r_bar, Vo, R, B, rho)
    print(a_bar)

    chi = yaw_angle * (1 + 0.6 * a_bar)

    a_n_1 = 0  
    a_prime_n_1 = 0  
    p_n_values = np.zeros(len(azimuth_angles))  # Initialize array to store p_n values
    p_t_values = np.zeros(len(azimuth_angles))  # Initialize array to store p_t values
    alpha_values = np.zeros(len(azimuth_angles))  # Initialize array to store alpha values
    phi_values = np.zeros(len(azimuth_angles))

    for i, psi in enumerate(azimuth_angles):  # Loop over azimuth angles
        for k in range(max_iterations):  
            # old
            #phi = np.arctan(((1 - a_n_1) * Vo) / ((1 + a_prime_n_1) * omega * r))
            #phi_yaw = phi + yaw_angle * np.cos(psi)

            U_n = glauert_yaw_correction(a_n_1, Vo, r, R, chi, psi,yaw_angle)
            #U_n = (1 - a_n_1) * Vo * np.cos(yaw_angle+psi)
            U_t = (1 + a_prime_n_1) * omega * r
            phi_yaw = np.arctan(U_n / (U_t))

            alpha = phi_yaw - (theta_p + beta)
            Cl, Cd = Cl_Cd_coeff(np.rad2deg(alpha))
            
            Ct = Cl * np.sin(phi_yaw) - Cd * np.cos(phi_yaw)
            Cn = Cl * np.cos(phi_yaw) + Cd * np.sin(phi_yaw)
            sigma = (B * c) / (2 * np.pi * r)
            
            F_tip = (2 / np.pi) * np.arccos(np.exp(- (B / 2) * ((R - r) / (r * np.sin(abs(phi_yaw))))))  # Tip loss
            F_root = (2 / np.pi) * np.arccos(np.exp(- (B / 2) * ((r - (0.2 * R)) / (r * np.sin(abs(phi_yaw))))))  # Root loss
            F = F_tip * F_root
            
            dCT = ((1 - a_n_1)**2 * Cn * sigma) / (F * np.sin(phi_yaw)**2)  

            # Update axial induction factor (a)
            if 0 <= a_n_1 < 1/3:
                a_star = dCT / (4 * (1 - a_n_1))  
            elif 1/3 <= a_n_1 < 1:
                a_star = dCT / (4 * (1 - 0.25 * (5 - 3 * a_n_1) * a_n_1))  

            a_n = f * a_star + (1 - f) * a_n_1  

            a_prime_star = (sigma * Ct * (1 + a_prime_n_1)) / (4 * F * np.sin(phi_yaw) * np.cos(phi_yaw))  
            a_prime_n = f * a_prime_star + (1 - f) * a_prime_n_1  

            
    
            #V_rel = U_n / np.sin(phi_yaw)  # Adjusted relative velocity
            V_rel = np.sqrt(U_n**2 +U_t**2) 
            
            #V_rel = (Vo * (1 - a_n)) / np.sin(phi_yaw)  

            p_n = 0.5 * rho * V_rel**2 * c * Cn  # Normal force per unit area (p_n)
            p_t = 0.5 * rho * V_rel**2 * c * Ct  # Tangential force per unit area (p_t)

            # Store results for each azimuth angle
            p_n_values[i] = p_n
            p_t_values[i] = p_t
            alpha_values[i] = alpha
            phi_values[i] = phi_yaw
                    
        # Convergence check
            if np.all(np.abs(a_n - a_n_1) < epsilon) and np.all(np.abs(a_prime_n - a_prime_n_1) < epsilon):
                break  

            a_n_1 = a_n  
            a_prime_n_1 = a_prime_n  

    return p_n_values, p_t_values, alpha_values, phi_values, a_n_1, a_prime_n_1
