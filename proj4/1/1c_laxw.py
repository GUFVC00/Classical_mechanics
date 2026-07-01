import numpy as np
import matplotlib.pyplot as plt



def lax_w(A,a,N):
    M = int(1e3)
    u = np.zeros((N,M))
    x = np.linspace(0,1,N)
    u[:,0] = A*np.exp(-((x-1/2)/a)**2)
    epslon = 1e-2
    dt = 1e-2
    dx = 1/N
    beta = epslon*(dt/dx)
    for i in range(M-1):
        for j in range(1,N-1):
            u[j,i+1] = u[j,i] - (1/4)*beta*(u[j+1,i]**2 - u[j-1,i]**2) +(
            (1/8)*beta**2*((u[j+1,i] + u[j,i])*(u[j+1,i]**2 - u[j,i]**2) - (u[j,i] + u[j-1,i])*(u[j,i]**2 + u[j-1,i]**2)))

    return x,u


list1 = [1, 2, 3, 4]
list2 = [0.2, 0.1, 0.05, 0.02]
selected_time = [0, 200, 500, 800, 999]
N = int(1e2)

fig, axes = plt.subplots(2, 2, figsize=(14, 10), sharex=True, sharey=True)
axes = axes.flatten()  # Flatten to iterate easily

for idx, (A, a) in enumerate(zip(list1, list2)):
    x, u_matrix = lax_w(A, a,N)
    ax = axes[idx]
    
    # Plot each time step on the current subplot
    for dt in selected_time:
        ax.plot(x, u_matrix[:, dt], label=f't = {dt}')
    
    ax.set_title(f'Parameters: A={A}, a={a}', fontsize=12)
    ax.grid(True, linestyle='--', alpha=0.6)
    ax.legend(loc='upper right', fontsize=9)

# Add global labels
fig.suptitle('Lax Wendroff Method Comparison', fontsize=16, fontweight='bold')
fig.text(0.5, 0.04, 'Space (x)', ha='center', fontsize=14)
fig.text(0.04, 0.5, 'u(x,t)', va='center', rotation='vertical', fontsize=14)

plt.tight_layout(rect=[0.05, 0.05, 0.95, 0.95])
plt.savefig('figures/lw_e-2')
plt.show()

cenarios = {
    "A=1, a=0.2": lax_w(A=1, a=0.2,N=100), 
    "A=2, a=0.1": lax_w(A=2, a=0.1,N=100),
    "A=3, a=0.05":lax_w(A=3, a=0.05,N=100),
    "A=4, a=0.02":lax_w(A=4, a=0.02,N=100)
}

plt.figure(figsize=(10, 6))


time = np.arange(int(1e3)) 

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
plt.savefig('figures/wlw_e-2')
plt.show()
