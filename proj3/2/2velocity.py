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
obs_j_top = 10
obs_j_bottom = 0
obs_i_start = 20
obs_i_end = 40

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

# 4. Draw the solid obstacle block so we can see what the fluid is hitting
obs_width = (obs_i_end - obs_i_start) * dx
obs_height = obs_j_top * dy
rect = patches.Rectangle((obs_i_start * dx, 0.0), obs_width, obs_height, 
                         linewidth=1, edgecolor='black', facecolor='dimgray', zorder=3)
ax.add_patch(rect)

# 5. Formatting
ax.set_title("Velocity Flow Field around a Rectangular Obstacle", fontsize=14)
ax.set_xlabel("X-distance (m)")
ax.set_ylabel("Y-distance (m)")
ax.set_xlim([0, (Nx - 1) * dx])
ax.set_ylim([0, (Ny - 1) * dy])

plt.tight_layout()
plt.savefig('figures/R2_velocity')
plt.show()