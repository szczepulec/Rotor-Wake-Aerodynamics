import numpy as np
from scipy.interpolate import interp1d

def blade_twist(r, R):
    if r / R >= 0.2:
        beta = 14 * (1 - (r / R)) #in degrees
    else:
        beta = 0  # Assuming no twist for r/R <= 0.2
    
    return beta

def blade_chord(r, R):
    if r / R >= 0.2:
        c = (3 * (1 - (r / R)) + 1)
    else:
        c = 3.4  # Assuming minimum chord length of 1m for r/R <= 0.2
    
    return c

def Cl_Cd_coeff(alpha):

    # Load airfoil data from file
    data = np.loadtxt("airfoildata.txt")
    
    # Extract columns
    alphas = data[:, 0]  # Angle of attack (in degrees)
    Cl_values = data[:, 1]  # Lift coefficient
    Cd_values = data[:, 2]  # Drag coefficient
    
    # Create interpolation functions
    Cl_interp = interp1d(alphas, Cl_values, kind='linear', fill_value='extrapolate')
    Cd_interp = interp1d(alphas, Cd_values, kind='linear', fill_value='extrapolate')
    
    # Compute interpolated values
    Cl = Cl_interp(alpha)
    Cd = Cd_interp(alpha)
    
    return Cl, Cd

def BEM_algo(lam, theta_p, r, Vo, R, B, rho, beta, c, 
             tip_correction=True, root_correction=True, glauert_correction=True):


    omega = lam * Vo / R  # Rotor angular velocity in rad/s
    
    # Convert angles from degrees to radians for trigonometric calculations
    theta_p = np.deg2rad(theta_p)  # Convert pitch angle to radians
    beta = np.deg2rad(beta)  # Convert blade twist angle to radians

    # Convergence criteria and max iterations
    max_iterations = 100  
    epsilon = 1e-8  
    f = 0.1  # Under-relaxation factor

    # Initial guesses for axial and tangential induction factors
    a_n_1 = 0  
    a_prime_n_1 = 0  

    for k in range(max_iterations):      
        # Calculate flow angle (phi)
        phi = np.arctan(((1 - a_n_1) * Vo) / ((1 + a_prime_n_1) * omega * r))

        # Angle of attack (alpha)
        alpha = phi - (theta_p + beta)  

        # Get Cl and Cd values
        Cl, Cd = Cl_Cd_coeff(np.rad2deg(alpha))

        # Compute normal and tangential force coefficients
        Ct = Cl * np.sin(phi) - Cd * np.cos(phi)
        Cn = Cl * np.cos(phi) + Cd * np.sin(phi)

        # Solidity factor
        sigma = (B * c) / (2 * np.pi * r)  

        if tip_correction:
            F_tip = (2 / np.pi) * np.arccos(np.exp(- (B / 2) * ((R - r) / (r * np.sin(abs(phi))))))
        else:
            F_tip = 1.0

        
        if root_correction:
            F_root = (2 / np.pi) * np.arccos(np.exp(- (B / 2) * ((r - (0.2 * R)) / (r * np.sin(abs(phi))))))
        else:
            F_root = 1.0

        
        F = F_tip * F_root
        F = max(F, 1e-4)  # Avoid division by zero or very small F


        # Corrected thrust coefficient
        dCT = ((1 - a_n_1)**2 * Cn * sigma) / (F * np.sin(phi)**2)  

        if glauert_correction:
            if 0 <= a_n_1 < 1/3:
                a_star = dCT / (4 * (1 - a_n_1))  
            elif 1/3 <= a_n_1 < 1:
                a_star = dCT / (4 * (1 - 0.25 * (5 - 3 * a_n_1) * a_n_1))  
        else:
            a_star = dCT / (4 * (1 - a_n_1))  # Basic BEM, no correction
 

        a_n = f * a_star + (1 - f) * a_n_1  

        # Update tangential induction factor (a')
        a_prime_star = (sigma * Ct * (1 + a_prime_n_1)) / (4 * F * np.sin(phi) * np.cos(phi))  
        a_prime_n = f * a_prime_star + (1 - f) * a_prime_n_1  

        # Compute relative velocity (V_rel)
        V_rel = (Vo * (1 - a_n)) / np.sin(phi)  

        # Calculate normal and tangential forces
        p_n = 0.5 * rho * V_rel**2 * c * Cn  
        p_t = 0.5 * rho * V_rel**2 * c * Ct  

        #Circulation
        gamma = 0.5*V_rel*Cl*c

        # Convergence check
        if np.abs(a_n - a_n_1) < epsilon and np.abs(a_prime_n - a_prime_n_1) < epsilon:
            break  

        # Update previous values for the next iteration
        a_n_1 = a_n  
        a_prime_n_1 = a_prime_n  

    return p_n, p_t, alpha, phi, a_n, a_prime_n, gamma
