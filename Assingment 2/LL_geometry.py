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

