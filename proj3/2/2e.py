import numpy as np
import matplotlib.pyplot as plt

def update_psi(Nx, Ny, w_psi, psi_t, zeta_t): 
    # Define TWO obstacles
    obs1_start, obs1_end = int(0.2 * Nx), int(0.3 * Nx)
    obs2_start, obs2_end = int(0.5 * Nx), int(0.6 * Nx)
    obs_j_top = 10  
    
    for i in range(1, Nx - 1):
        for j in range(1, Ny - 1):
            # Check if we are inside EITHER block
            in_block_1 = (obs1_start <= i <= obs1_end and j <= obs_j_top)
            in_block_2 = (obs2_start <= i <= obs2_end and j <= obs_j_top)
            
            if in_block_1 or in_block_2:
                continue
            
            # Eq 15
            psi_new = 0.25 * (psi_t[i+1, j] + psi_t[i-1, j] + psi_t[i, j+1] + psi_t[i, j-1] + zeta_t[i, j])
            psi_t[i, j] = (1 - w_psi) * psi_t[i, j] + w_psi * psi_new

    # UPDATE BOUNDARY CONDITIONS FOR PSI
    psi_t[0, :] = psi_t[2, :]            
    psi_t[-1, :] = psi_t[-3, :]          
    psi_t[:, -1] = 2 + psi_t[:, -3]      

def update_zeta(psi_t, Nx, Ny, zeta_t, w_zeta, R):
    # Define TWO obstacles
    obs1_start, obs1_end = int(0.2 * Nx), int(0.3 * Nx)
    obs2_start, obs2_end = int(0.5 * Nx), int(0.6 * Nx)
    obs_j_top = 10  

    # --- BLOCK 1 BOUNDARIES ---
    new_zeta_front1 = -2 * psi_t[obs1_start - 1, 1:obs_j_top]
    new_zeta_top1   = -2 * psi_t[obs1_start:obs1_end+1, obs_j_top + 1]
    new_zeta_back1  = -2 * psi_t[obs1_end + 1, 1:obs_j_top]
    
    zeta_t[obs1_start, 1:obs_j_top] = (1 - w_zeta) * zeta_t[obs1_start, 1:obs_j_top] + w_zeta * new_zeta_front1
    zeta_t[obs1_start:obs1_end+1, obs_j_top] = (1 - w_zeta) * zeta_t[obs1_start:obs1_end+1, obs_j_top] + w_zeta * new_zeta_top1
    zeta_t[obs1_end, 1:obs_j_top] = (1 - w_zeta) * zeta_t[obs1_end, 1:obs_j_top] + w_zeta * new_zeta_back1

    # --- BLOCK 2 BOUNDARIES ---
    new_zeta_front2 = -2 * psi_t[obs2_start - 1, 1:obs_j_top]
    new_zeta_top2   = -2 * psi_t[obs2_start:obs2_end+1, obs_j_top + 1]
    new_zeta_back2  = -2 * psi_t[obs2_end + 1, 1:obs_j_top]
    
    zeta_t[obs2_start, 1:obs_j_top] = (1 - w_zeta) * zeta_t[obs2_start, 1:obs_j_top] + w_zeta * new_zeta_front2
    zeta_t[obs2_start:obs2_end+1, obs_j_top] = (1 - w_zeta) * zeta_t[obs2_start:obs2_end+1, obs_j_top] + w_zeta * new_zeta_top2
    zeta_t[obs2_end, 1:obs_j_top] = (1 - w_zeta) * zeta_t[obs2_end, 1:obs_j_top] + w_zeta * new_zeta_back2

    # UPDATE ZETA (Vorticity)
    for i in range(1, Nx - 1):
        for j in range(1, Ny - 1):
            in_block_1 = (obs1_start <= i <= obs1_end and j <= obs_j_top)
            in_block_2 = (obs2_start <= i <= obs2_end and j <= obs_j_top)
            
            if in_block_1 or in_block_2:
                continue
            
            # Eq 16
            diffusive = 0.25 * (zeta_t[i+1, j] + zeta_t[i-1, j] + zeta_t[i, j+1] + zeta_t[i, j-1])
            convective = (R / 16) * (
                (psi_t[i+1, j] - psi_t[i-1, j]) * (zeta_t[i, j+1] - zeta_t[i, j-1]) - 
                (psi_t[i, j+1] - psi_t[i, j-1]) * (zeta_t[i+1, j] - zeta_t[i-1, j])
            )
            
            zeta_t[i, j] = (1 - w_zeta) * zeta_t[i, j] + w_zeta * (diffusive + convective)

    # UPDATE OUTER BOUNDARY CONDITIONS FOR ZETA
    zeta_t[-1, :] = zeta_t[-3, :]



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

import matplotlib.patches as patches

# 1. Create coordinate grids for plotting
x = np.arange(Nx) * dx
y = np.arange(Ny) * dy
X, Y = np.meshgrid(x, y)

# Matplotlib expects shapes (Ny, Nx) for 2D plotting, so we transpose u and v
U_plot = U.T
V_plot = V.T

# Calculate the speed magnitude to color-code the plot
speed = np.sqrt(U_plot**2 + V_plot**2)

# 2. Setup the figure
fig, ax = plt.subplots(figsize=(10, 4))


# Streamplot (Continuous Flow Lines)
strm = ax.streamplot(X, Y, U_plot, V_plot, color=speed, cmap='viridis', linewidth=1.2, density=1.5)
fig.colorbar(strm.lines, ax=ax, label='Velocity Magnitude (m/s)')



# Draw the solid obstacle blocks
import matplotlib.patches as patches

# Block 1 Geometry
obs1_x_start = int(0.2 * Nx) * dx
obs1_width = (int(0.3 * Nx) - int(0.2 * Nx)) * dx
obs_height = 10 * dy

# Block 2 Geometry
obs2_x_start = int(0.5 * Nx) * dx
obs2_width = (int(0.6 * Nx) - int(0.5 * Nx)) * dx

# Create patches for Block 1
obs1_top = patches.Rectangle((obs1_x_start, 0), obs1_width, obs_height, linewidth=1, edgecolor='black', facecolor='gray', zorder=3)
obs1_bottom = patches.Rectangle((obs1_x_start, -obs_height), obs1_width, obs_height, linewidth=1, edgecolor='black', facecolor='gray', zorder=3)

# Create patches for Block 2
obs2_top = patches.Rectangle((obs2_x_start, 0), obs2_width, obs_height, linewidth=1, edgecolor='black', facecolor='gray', zorder=3)
obs2_bottom = patches.Rectangle((obs2_x_start, -obs_height), obs2_width, obs_height, linewidth=1, edgecolor='black', facecolor='gray', zorder=3)

# Add them all to the plot
ax = plt.gca()
ax.add_patch(obs1_top)
ax.add_patch(obs1_bottom)
ax.add_patch(obs2_top)
ax.add_patch(obs2_bottom)

ax.set_title("Velocity Flow Field around a Rectangular Obstacle", fontsize=14)
ax.set_xlabel("X-distance (m)")
ax.set_ylabel("Y-distance (m)")
ax.set_xlim([0, (Nx - 1) * dx])
ax.set_ylim([0, (Ny - 1) * dy])

plt.tight_layout()
plt.savefig('figures/2evelocities_R05')
plt.show()