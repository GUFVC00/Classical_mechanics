import numpy as np
import matplotlib.pyplot as plt

def disp_eq(alpha,a):
    N = int(1e2)  #spatial coordinates
    M = int(1e4)  #time steps
    u = np.zeros((N,M))
    A,dt,dx = 1,1e-6,1e-1
    gamma = -alpha*(dt/dx**3)
    x = np.linspace(0,1,N)
    u[:,0] = A*np.exp(-((x-0.5)/a)**2)

    for i in range(1,M):
        u[0,i] = u[0,0]
        u[1,i] = u[1,0]
        u[N-2,i] = u[N-2,0]
        u[N-1,i] = u[N-1,0]
    for j in range(2,N-2):
        u[j, 1] = u[j, 0] - 0.5*gamma*(u[j+2, 0] - 2*u[j+1, 0] + 2*u[j-1, 0] - u[j-2, 0])


    for i in range(1,M-1):
        for j in range(2,N-2):
            u[j,i+1] = u[j,i-1] - 0.5*gamma*(u[j+2,i]-2*u[j+1,i]+2*u[j-1,i]-u[j-2,i])


    return x,u

a_list = [0.01,0.02,0.03,0.04]
alpha_list = [0.7,0.8,0.9,1]
selected_time = [0, 200, 500, 800, 10000 -1]

N = int(1e2)

fig, axes = plt.subplots(2, 2, figsize=(14, 10), sharex=True, sharey=True)
axes = axes.flatten()  # Flatten to iterate easily

for idx, (alpha, a) in enumerate(zip(alpha_list, a_list)):
    x, u_matrix = disp_eq(alpha, a)
    ax = axes[idx]
    
    # Plot each time step on the current subplot
    for dt in selected_time:
        ax.plot(x, u_matrix[:, dt], label=f't = {dt}')
    
    ax.set_title(f'Parameters: alpha={alpha}, a={a}', fontsize=12)
    ax.grid(True, linestyle='--', alpha=0.6)
    ax.legend(loc='upper right', fontsize=9)

# Add global labels
fig.suptitle('Dispersion equation', fontsize=16, fontweight='bold')
fig.text(0.5, 0.04, 'Space (x)', ha='center', fontsize=14)
fig.text(0.04, 0.5, 'u(x,t)', va='center', rotation='vertical', fontsize=14)

plt.tight_layout(rect=[0.05, 0.05, 0.95, 0.95])
plt.savefig('figures/disp_2c_1e4')
plt.show()

cenarios = {
    "alpha=0.7, a=0.2": disp_eq(alpha=0.7, a=0.2), 
    "alpha=0.8, a=0.1": disp_eq(alpha=0.8, a=0.1),
    "alpha=0.9, a=0.05":disp_eq(alpha=0.9, a=0.05),
    "alpha=1, a=0.02":disp_eq(alpha=1, a=0.02)
}

plt.figure(figsize=(10, 6))


time = np.arange(int(1e4)) 

for label, (x, u_matrix) in cenarios.items():
    total_mass = np.trapz(u_matrix, x, axis=0)
    x_avg = np.trapz(x[:, None] * u_matrix, x, axis=0) / total_mass
    x2_avg = np.trapz((x[:, None]**2) * u_matrix, x, axis=0) / total_mass
    sigma_x = np.sqrt(x2_avg - x_avg**2)
    plt.plot(time, sigma_x, label=label, linewidth=2)

plt.title('time evolution of $\sigma_x(t)$')
plt.xlabel('Time step ($t$)')
plt.ylabel('Width wave $\sigma_x(t)$')
plt.legend()
plt.grid(True, linestyle='--')
plt.savefig('figures/wdisp_2c_1e4')
plt.show()
