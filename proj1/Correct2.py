import numpy as np
import matplotlib.pyplot as plt

def stadium(x, y, vx, vy, dt, R, alpha):
    # Advance position
    x += vx * dt 
    y += vy * dt
    
    # Centers of the semicircles
    cx_right = alpha * R
    cx_left = -alpha * R
    
    dC_right = (x - cx_right)**2 + y**2
    dC_left = (x - cx_left)**2 + y**2
    
    # Microscopic pullback to prevent the particle from getting "stuck" in the wall
    eps = 1e-7
    
    # Right semicircle collision
    if dC_right >= R**2 and x > cx_right:
        norm = np.sqrt(dC_right)
        nx = (x - cx_right) / norm
        ny = y / norm
        vdotn = vx * nx + vy * ny
        
        if vdotn > 0: # Only reflect if moving outward
            vx -= 2 * vdotn * nx
            vy -= 2 * vdotn * ny
            
        # Snap back slightly inside the boundary
        x = cx_right + nx * R * (1 - eps)
        y = ny * R * (1 - eps)
        
    # Left semicircle collision
    elif dC_left >= R**2 and x < cx_left:
        norm = np.sqrt(dC_left)
        nx = (x - cx_left) / norm
        ny = y / norm
        vdotn = vx * nx + vy * ny
        
        if vdotn > 0:
            vx -= 2 * vdotn * nx
            vy -= 2 * vdotn * ny
            
        x = cx_left + nx * R * (1 - eps)
        y = ny * R * (1 - eps)
        
    # Top and bottom flat walls
    elif abs(y) >= R and abs(x) <= cx_right:
        if y * vy > 0: # Only reflect if moving towards the wall
            vy = -vy
        y = np.sign(y) * R * (1 - eps)
        
    return x, y, vx, vy

def lyap(alpha):
    R = 1.0
    
    # 1. Asymmetric Initial Conditions to force chaotic bouncing
    x, y = 0.1, 0.05
    vx, vy = 0.6, 0.8 
    
    # 2. Setup the Perturbation
    d0 = 1e-8
    x2, y2 = x + d0, y
    vx2, vy2 = vx, vy + d0
    
    # Normalize the initial 4D perturbation distance
    dist = np.sqrt((x-x2)**2 + (y-y2)**2 + (vx-vx2)**2 + (vy-vy2)**2)
    x2 = x + (x2-x) * (d0/dist)
    y2 = y + (y2-y) * (d0/dist)
    vx2 = vx + (vx2-vx) * (d0/dist)
    vy2 = vy + (vy2-vy) * (d0/dist)
    
    # 3. Time parameters
    dt = 1e-3          # Increased dt to simulate more total time faster
    tot = int(2e5)     # Total iterations
    sum_log = 0.0
    renorm_steps = 20  # How often we check and rescale
    
    for ite in range(1, tot + 1):
        # Evolve both trajectories
        x, y, vx, vy = stadium(x, y, vx, vy, dt, R, alpha) 
        x2, y2, vx2, vy2 = stadium(x2, y2, vx2, vy2, dt, R, alpha)
        
        # Periodically calculate divergence and renormalize
        if ite % renorm_steps == 0:
            # Full 4D phase-space distance
            d = np.sqrt((x-x2)**2 + (y-y2)**2 + (vx-vx2)**2 + (vy-vy2)**2)
            
            if d > 0:
                sum_log += np.log(d / d0)
                
                # Pull trajectory 2 back to distance d0 from trajectory 1
                scale = d0 / d
                x2 = x + (x2 - x) * scale
                y2 = y + (y2 - y) * scale
                vx2 = vx + (vx2 - vx) * scale
                vy2 = vy + (vy2 - vy) * scale

    # 4. Normalize by the actual simulated time (T = tot * dt)
    total_time = tot * dt
    return sum_log / total_time

# --- Main Execution ---
print("Calculating Lyapunov exponents... (This may take a minute or two)")

# Calculate alpha from 0.0 to 1.0. 
# Note: alpha = 0 is a perfect circle (integrable/regular, so lambda ~ 0)
alphas = np.linspace(0, 1.0, 20)
Lyapunov = []

for alpha in alphas:
    l = lyap(alpha)
    Lyapunov.append(l)
    print(f"Alpha: {alpha:.2f} | Lyapunov: {l:.4f}")

# Plotting
plt.figure(figsize=(8, 5))
plt.plot(alphas, Lyapunov, 'o-', markersize=5, label='Lyapunov exponent')
plt.axhline(0, color='black', linestyle='--', linewidth=1) # Zero reference line
plt.title("Lyapunov Exponent vs. Alpha (Stadium Billiard)")
plt.xlabel(r"$\alpha$ (Stadium elongation)")
plt.ylabel(r"$\lambda$ (Lyapunov Exponent)")
plt.grid(True, linestyle=':', alpha=0.7)
plt.legend()
plt.tight_layout()

plt.savefig('Lyapunov_alpha_corrected.png', dpi=300)
plt.show()