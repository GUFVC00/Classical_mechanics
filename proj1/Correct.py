import numpy as np
import matplotlib.pyplot as plt

# Stadium parameters
R = 1
alpha = 1e-2# half length of straight section

# Initial position
x = R/4
y = 0.0

# Initial velocity (random direction)
vx = 0.0
vy = 0.5
vnorm = np.sqrt(vx**2 + vy**2)
"""vx /= vnorm
vy /= vnorm"""

# Simulation parameters
dt = 1e-3
steps = 200000

# Storage
traj_x = []
traj_y = []

phase_x = []
phase_vx = []

for t in range(steps):

    # Move particle
    x += vx * dt
    y += vy * dt

    # ----- RIGHT SEMICIRCLE -----
    dR = (x - alpha*R)**2 + y**2
    if dR >= R**2 and x > alpha*R:

        norm = np.sqrt(dR)

        nx = (x - alpha*R) / norm
        ny = y / norm

        vdotn = vx*nx + vy*ny

        vx -= 2*vdotn*nx
        vy -= 2*vdotn*ny

        # project back to boundary
        x = alpha*R + (x - alpha*R) * R / norm
        y = y * R / norm

    # ----- LEFT SEMICIRCLE -----
    dL = (x + alpha*R)**2 + y**2
    if dL >= R**2 and x < -alpha*R:

        norm = np.sqrt(dL)

        nx = (x + alpha*R) / norm
        ny = y / norm

        vdotn = vx*nx + vy*ny

        vx -= 2*vdotn*nx
        vy -= 2*vdotn*ny

        # project back to boundary
        x = -alpha*R + (x + alpha*R) * R / norm
        y = y * R / norm

    # ----- STRAIGHT WALLS -----
    if abs(y) >= R and abs(x) <= alpha*R:

        vy = -vy
        y = np.sign(y)*R

    # Save trajectory
    traj_x.append(x)
    traj_y.append(y)

    # Poincaré section
    if traj_y[t-1]*traj_y[t] < 0:
        phase_x.append(x)
        phase_vx.append(vx)


# ---------- PLOTS ----------

# Trajectory
plt.figure()
plt.plot(traj_x, traj_y, '.', markersize=1)
plt.gca().set_aspect('equal')
plt.title("Stadium Billiard Trajectory")
plt.xlabel("x")
plt.ylabel("y")
plt.grid(True)
plt.show()

# Phase space
plt.figure()
plt.plot(phase_x, phase_vx, '.', markersize=2)
plt.title("Poincaré Section")
plt.xlabel("x")
plt.ylabel("v_x")
plt.grid(True)
plt.show()