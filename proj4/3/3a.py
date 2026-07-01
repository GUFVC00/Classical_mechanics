import numpy as np
import matplotlib.pyplot as plt
import os

def kdv_eq(A, a):
    N = int(1e2)  # 100 spatial coordinates
    M = int(1e4)  # 10000 time steps
    u = np.zeros((N, M))

    #gamma = 0.06
    #beta = 0.03
    gamma = 0.0005  
    beta = 0.01
    
    x = np.linspace(0, 1, N)
    u[:, 0] = A * (1 - np.tanh((x - 0.25) / a))

    # --- TIME STEP 1 (Initialization) ---
    u[0, 1] = u[0, 0]
    u[1, 1] = u[1, 0]
    u[N-2, 1] = u[N-2, 0]
    u[N-1, 1] = u[N-1, 0]
    
    for j in range(2, N-2):
        u[j, 1] = u[j, 0] - (1/6)*beta*(u[j+1, 0] + u[j, 0] + u[j-1, 0]) * (u[j+1, 0] - u[j-1, 0]) - \
                  0.5 * gamma * (u[j+2, 0] - 2*u[j+1, 0] + 2*u[j-1, 0] - u[j-2, 0])

    # --- MAIN LEAPFROG LOOP ---
    for i in range(1, M-1):
        u[0, i+1] = u[0, 0]
        u[N-1, i+1] = u[N-1, 0]
        
        # 1. Near-Left Boundary (j = 1) -> Upper sign (-)
        nl_1 = (1/3) * beta * (u[2, i] + u[1, i] + u[0, i]) * (u[2, i] - u[0, i])
        dp_1 = 2 * gamma * (u[4, i] - 3*u[3, i] + 3*u[2, i] - u[1, i])
        u[1, i+1] = u[1, i-1] - nl_1 - dp_1
        
        # 2. Main Interior (j = 2 to N-3)
        for j in range(2, N-2):
            u[j, i+1] = u[j, i-1] - (1/3)*beta*(u[j+1, i] + u[j, i] + u[j-1, i]) * (u[j+1, i] - u[j-1, i]) - \
                        gamma * (u[j+2, i] - 2*u[j+1, i] + 2*u[j-1, i] - u[j-2, i])
        
        # 3. Near-Right Boundary (j = N-2) -> Lower sign (+)
    
        nl_edge = (1/3) * beta * (u[N-1, i] + u[N-2, i] + u[N-3, i]) * (u[N-1, i] - u[N-3, i])
        dp_edge = 2 * gamma * (u[N-2, i] - 3*u[N-3, i] + 3*u[N-4, i] - u[N-5, i])
        u[N-2, i+1] = u[N-2, i-1] - nl_edge + dp_edge

    return x, u


a_list = [0.1, 0.2, 0.3, 0.4]
A_list = [1, 0.9, 0.8, 0.7]
selected_time = [0, 2000, 5000, 8000, 9999]

fig, axes = plt.subplots(2, 2, figsize=(14, 10), sharex=True, sharey=True)
axes = axes.flatten()

for idx, (A, a) in enumerate(zip(A_list, a_list)):
    x, u_matrix = kdv_eq(A, a)
    ax = axes[idx]
    for dt in selected_time:
        ax.plot(x, u_matrix[:, dt], label=f't = {dt}')
    ax.set_title(f'Parameters: A={A}, a={a}', fontsize=12)
    ax.grid(True, linestyle='--', alpha=0.6)
    ax.legend(loc='upper right', fontsize=9)

fig.suptitle('KdV Equation Simulation ', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig('figures/3b')
plt.show()