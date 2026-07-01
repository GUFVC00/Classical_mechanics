import numpy as np
import matplotlib.pyplot as plt

def update_psi(Nx, Ny, w_psi, psi_t, zeta_t): 
    obs_i_start = int(0.2 * Nx)
    obs_i_end = int(0.4 * Nx)
    obs_j_top = 10  
    
    for i in range(1, Nx - 1):
        for j in range(1, Ny - 1):
            if obs_i_start <= i <= obs_i_end and j <= obs_j_top:
                continue
            
            # Eq 15
            psi_new = 0.25 * (psi_t[i+1, j] + psi_t[i-1, j] + psi_t[i, j+1] + psi_t[i, j-1] + zeta_t[i, j])
            psi_t[i, j] = (1 - w_psi) * psi_t[i, j] + w_psi * psi_new

    # UPDATE BOUNDARY CONDITIONS FOR PSI
    psi_t[0, :] = psi_t[2, :]            # AH (Left boundary)
    psi_t[-1, :] = psi_t[-3, :]          # FG (Right boundary)
    psi_t[:, -1] = 2 + psi_t[:, -3]      # GH (Top boundary)
    


def update_zeta(psi_t, Nx, Ny, zeta_t, w_zeta, R):
    obs_i_start = int(0.2 * Nx)
    obs_i_end = int(0.4 * Nx)
    obs_j_top = 10  

    # UPDATE OBSTACLE BOUNDARY CONDITIONS FOR ZETA (WITH RELAXATION)
    new_zeta_front = -2 * psi_t[obs_i_start - 1, 1:obs_j_top]
    new_zeta_top   = -2 * psi_t[obs_i_start:obs_i_end+1, obs_j_top + 1]
    new_zeta_back  = -2 * psi_t[obs_i_end + 1, 1:obs_j_top]
    
    zeta_t[obs_i_start, 1:obs_j_top] = (1 - w_zeta) * zeta_t[obs_i_start, 1:obs_j_top] + w_zeta * new_zeta_front
    zeta_t[obs_i_start:obs_i_end+1, obs_j_top] = (1 - w_zeta) * zeta_t[obs_i_start:obs_i_end+1, obs_j_top] + w_zeta * new_zeta_top
    zeta_t[obs_i_end, 1:obs_j_top] = (1 - w_zeta) * zeta_t[obs_i_end, 1:obs_j_top] + w_zeta * new_zeta_back

    # UPDATE ZETA (Vorticity)
    for i in range(1, Nx - 1):
        for j in range(1, Ny - 1):
            if obs_i_start <= i <= obs_i_end and j <= obs_j_top:
                continue
            
            # Eq 16
            diffusive = 0.25 * (zeta_t[i+1, j] + zeta_t[i-1, j] + zeta_t[i, j+1] + zeta_t[i, j-1])
            convective = (R / 16) * (
                (psi_t[i+1, j] - psi_t[i-1, j]) * (zeta_t[i, j+1] - zeta_t[i, j-1]) - 
                (psi_t[i, j+1] - psi_t[i, j-1]) * (zeta_t[i+1, j] - zeta_t[i-1, j])
            )
            
            zeta_new = diffusive + convective
            zeta_t[i, j] = (1 - w_zeta) * zeta_t[i, j] + w_zeta * zeta_new

    # UPDATE OUTER BOUNDARY CONDITIONS FOR ZETA
    zeta_t[-1, :] = zeta_t[-3, :] # Right boundary
    


# --- Initialization ---
h = 1e-2
dx, dy = h, h
Nx, Ny = int(1e2), int(50) 

psi_t = np.zeros((Nx, Ny))
zeta_t  = np.zeros((Nx, Ny))

w_psi = 1.5  # Over-relaxation for psi
max_iterations = 5000

# --- Main Iterative Solver ---

print("Phase 1: Solving Stokes Flow (R=0)...")
R_phase1 = 0 
w_zeta_phase1 = 0.1
for iteration in range(int(max_iterations * 0.4)):
    update_psi(Nx, Ny, w_psi, psi_t, zeta_t)
    update_zeta(psi_t, Nx, Ny, zeta_t, w_zeta_phase1, R_phase1)

print("Phase 2: Solving Navier-Stokes (R=2)...")
R_phase2 = 2  
w_zeta_phase2 = 0.01 
for iteration in range(int(max_iterations * 0.6)): 
    update_psi(Nx, Ny, w_psi, psi_t, zeta_t)
    update_zeta(psi_t, Nx, Ny, zeta_t, w_zeta_phase2, R_phase2)

obs_j_top = 10
obs_j_bottom = 0
obs_i_start = 20
obs_i_end = 40

P_tyf = np.zeros(obs_j_top+1)
P_tyb = np.zeros(obs_j_top+1)
P_top = np.zeros(Nx)

rho_0 = 1.225
eta = 5
zeta_t /= h**2


# 1. Integrate UP the front face
for j in range(obs_j_bottom+1, obs_j_top-1):
    # Calculate d(zeta)/dx at level j and j+1 using central difference
    dzeta_dx_j   = (zeta_t[obs_i_start + 1, j] - zeta_t[obs_i_start - 1, j]) / (2 * dx)
    dzeta_dx_jp1 = (zeta_t[obs_i_start + 1, j + 1] - zeta_t[obs_i_start - 1, j + 1]) / (2 * dx)
    
    avg_dzeta_dx = 0.5 * (dzeta_dx_j + dzeta_dx_jp1)
    
    dP = rho_0 * eta * avg_dzeta_dx * dy
    P_tyf[j + 1] = P_tyf[j] + dP

P_top[obs_i_start] = P_tyf[obs_j_top-1] 

# Integrate ACROSS the top face (from front to back)
for i in range(obs_i_start+1, obs_i_end-1):
    # Calculate d(zeta)/dy at i and i+1 using central difference
    dzeta_dy_i   = (zeta_t[i, obs_j_top + 1] - zeta_t[i, obs_j_top - 1]) / (2 * dy)
    dzeta_dy_ip1 = (zeta_t[i + 1, obs_j_top + 1] - zeta_t[i + 1, obs_j_top - 1]) / (2 * dy)
    
    # Average the derivative (Trapezoidal rule)
    avg_dzeta_dy = 0.5 * (dzeta_dy_i + dzeta_dy_ip1)
    
    dP = -rho_0 * eta * avg_dzeta_dy * dx 
    
   
    P_top[i + 1] = P_top[i] + dP

# Link the top of the back face to the end of the top face
P_tyb[obs_j_top] = P_top[obs_i_end]

# Integrate DOWN the back face (from top to bottom)
for j in range(obs_j_top-1, obs_j_bottom+1, -1):
    dzeta_dx_j   = (zeta_t[obs_i_end + 1, j] - zeta_t[obs_i_end - 1, j]) / (2 * dx)
    dzeta_dx_jm1 = (zeta_t[obs_i_end + 1, j - 1] - zeta_t[obs_i_end - 1, j - 1]) / (2 * dx)
    avg_dzeta_dx = 0.5 * (dzeta_dx_j + dzeta_dx_jm1)
    dP = rho_0 * eta * avg_dzeta_dx * dy
    
    P_tyb[j - 1] = P_tyb[j] - dP

# 1. Front Force Integral
F_front = 0.0
for j in range(obs_j_bottom, obs_j_top-1):
    F_front += dy * 0.5 * (P_tyf[j] + P_tyf[j + 1])

# 2. Back Force Integral
F_back = 0.0
for j in range(obs_j_bottom, obs_j_top-1):
    F_back += dy * 0.5 * (P_tyb[j] + P_tyb[j + 1])

# 3. Net Pressure Drag (Form Drag)
# Force on front pushes right (+), Force on back pushes left (-)
net_pressure_drag = F_front - F_back


print(f"Front Face Force: {F_front:.4f} N/m")
print(f"Back Face Force:  {F_back:.4f} N/m")
print(f"Total Form Drag:  {net_pressure_drag:.4f} N/m")

# --- 4. Viscous Friction Drag (Top Face) ---
F_friction = 0.0

for i in range(obs_i_start, obs_i_end):
    # Average the vorticity at nodes i and i+1 along the top wall
    zeta_avg = 0.5 * (zeta_t[i, obs_j_top] + zeta_t[i + 1, obs_j_top])

    tau_w = -2*rho_0 * eta * zeta_avg

    F_friction += tau_w * dx

# --- 5. Total Absolute Drag ---
total_drag = net_pressure_drag + F_friction


print(f"Friction Drag (Viscous): {F_friction:.4f} N/m")
print(f"Total Drag Force:        {total_drag:.4f} N/m")
