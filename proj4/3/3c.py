import numpy as np
import matplotlib.pyplot as plt
import os

def kdv_eq():
    N = int(1e2)  # 100 spatial coordinates
    M = int(1e3)  # 1000 time steps
    u = np.zeros((N, M))

    gamma = 0.06
    beta = 0.03
    #gamma = 0.0005  
    #beta = 0.01
    
    x = np.linspace(0, 1, N)
    u[:, 0] = 3*(1/np.cosh(0.5*np.sqrt(5000)*(x-0.5)))**2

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



selected_time = [0, 200, 500, 800, 999]


x, u_matrix = kdv_eq()


plt.figure(figsize=(10, 6))


for dt in selected_time:
    plt.plot(x, u_matrix[:, dt], label=f't step = {dt}', linewidth=1.5)


plt.grid(True, linestyle='--', alpha=0.6)
plt.legend(loc='upper right', fontsize=10)
plt.title('Time Evolution of KdV Solitons', fontsize=14, fontweight='bold')
plt.xlabel('Space (x)', fontsize=12)
plt.ylabel('u(x,t)', fontsize=12)


plt.tight_layout()
plt.savefig('figures/3c_u1')
plt.show()


plt.figure(figsize=(10, 6))


time = np.arange(int(1e3)) 
total_mass = np.trapz(u_matrix, x, axis=0)
x_avg = np.trapz(x[:, None] * u_matrix, x, axis=0) / total_mass
x2_avg = np.trapz((x[:, None]**2) * u_matrix, x, axis=0) / total_mass
sigma_x = np.sqrt(x2_avg - x_avg**2)
plt.plot(time, sigma_x,  linewidth=2)

plt.title('time evolution of $\sigma_x(t)$')
plt.xlabel('Time step ($t$)')
plt.ylabel('Width wave $\sigma_x(t)$')
plt.legend()
plt.grid(True, linestyle='--')
plt.savefig('figures/3c_u1_w')
plt.show()

plt.plot(time,x_avg, linewidth=2)
plt.title('time evolution of average $x(t)$')
plt.xlabel('Time step ($t$)')
plt.ylabel('Average $\sigma_x(t)$')
plt.legend()
plt.grid(True, linestyle='--')
plt.savefig('figures/3c_u1_xavg')
plt.show()
