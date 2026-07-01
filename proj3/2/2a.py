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
R_phase2 = 0.5  
w_zeta_phase2 = 0.01 
for iteration in range(int(max_iterations * 0.6)): 
    update_psi(Nx, Ny, w_psi, psi_t, zeta_t)
    update_zeta(psi_t, Nx, Ny, zeta_t, w_zeta_phase2, R_phase2)

print("Simulation Complete. Plotting...")

# --- Vector Field Visualization (Unified Full Domain) ---

#  Calculate velocity components using central differences for the top half
U = np.zeros_like(psi_t)
V = np.zeros_like(psi_t)

U[1:-1, 1:-1] = (psi_t[1:-1, 2:] - psi_t[1:-1, 0:-2]) / (2 * dy)
V[1:-1, 1:-1] = -(psi_t[2:, 1:-1] - psi_t[0:-2, 1:-1]) / (2 * dx)


x = np.linspace(0, Nx * dx, Nx)
y = np.linspace(0, Ny * dy, Ny)

#  Create the mirrored arrays 
y_bottom = -y[1:][::-1]              # Flips 
U_bottom = U[:, 1:][:, ::-1]         # Flips U array to match bottom coordinates
V_bottom = -V[:, 1:][:, ::-1]        # Flips V array AND inverts the vertical direction


y_full = np.concatenate((y_bottom, y))
U_full = np.concatenate((U_bottom, U), axis=1)
V_full = np.concatenate((V_bottom, V), axis=1)

# Create the full meshgrid
X_full, Y_full = np.meshgrid(x, y_full, indexing='ij')

plt.figure(figsize=(10, 8))

# Calculate velocity magnitude for the color map
magnitude_full = np.sqrt(U_full.T**2 + V_full.T**2)

# Plot the unified streamplot!
plt.streamplot(X_full.T, Y_full.T, U_full.T, V_full.T, 
               color=magnitude_full, cmap='jet', density=1.5)


# Draw the solid obstacle blocks
import matplotlib.patches as patches
obs_x_start = int(0.2 * Nx) * dx
obs_width = (int(0.4 * Nx) - int(0.2 * Nx)) * dx
obs_height = 10 * dy

# Top and Bottom obstacles
obstacle_top = patches.Rectangle((obs_x_start, 0), obs_width, obs_height, 
                                 linewidth=1, edgecolor='black', facecolor='gray', zorder=3)
obstacle_bottom = patches.Rectangle((obs_x_start, -obs_height), obs_width, obs_height, 
                                    linewidth=1, edgecolor='black', facecolor='gray', zorder=3)

plt.gca().add_patch(obstacle_top)
plt.gca().add_patch(obstacle_bottom)

# Add a dashed line to show the line of symmetry
plt.axhline(0, color='white', linestyle='--', alpha=0.8, linewidth=1, zorder=4)

plt.title(f"Velocity Vector Field (Full Symmetric Domain, R={R_phase2})")
plt.xlabel("X Position")
plt.ylabel("Y Position")
plt.xlim(0, Nx * dx)
plt.ylim(-Ny * dy, Ny * dy) 
plt.savefig('figures/2b_R05')
plt.show()