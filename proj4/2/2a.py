import numpy as np
import matplotlib.pyplot as plt

def disp_eq(A,a):
    N = int(1e2)  #spatial coordinates
    M = int(1e4)  #time steps
    u = np.zeros((N,M))
    alpha,dt,dx = 1,1e-6,1e-1
    gamma = -alpha*(dt/dx**3)
    x = np.linspace(0,1,N)
    u[:,0] = A*np.exp(-((x-0.5)/a)**2)

    """for i in range(1,M):
        u[0,i] = u[0,0]
        u[1,i] = u[1,0]
        u[N-2,i] = u[N-2,0]
        u[N-1,i] = u[N-1,0]"""

    for j in range(2,N-2):
        u[j, 1] = u[j, 0] - 0.5*gamma*(u[j+2, 0] - 2*u[j+1, 0] + 2*u[j-1, 0] - u[j-2, 0])


    for i in range(1,M-1):
        u[0, i+1] = u[0, 0]
        u[N-1, i+1] = u[N-1, 0]
        
        # 1. Near-Left Boundary (j = 1) -> Upper sign (-)

        u[1, i+1] = u[1, i-1] - 2*gamma*(u[3,i]-3*u[2,i]+3*u[1,i]-u[0,i])
        for j in range(2,N-2):
            u[j,i+1] = u[j,i-1] - 0.5*gamma*(u[j+2,i]-2*u[j+1,i]+2*u[j-1,i]-u[j-2,i])

        u[N-2, i+1] = u[N-2, i-1] - 2*gamma*(u[N-5,i]-3*u[N-4,i]+3*u[N-3,i]-u[N-2,i])
    return x,u

a_list = [0.01,0.02,0.03,0.04]
A_list = [0.7,0.8,0.9,1]
selected_time = [0, 2000, 5000, 8000, 9999]

# Create a 2x2 grid of plots in one single figure
fig, axes = plt.subplots(2, 2, figsize=(14, 10), sharex=True, sharey=True)
axes = axes.flatten()  # Flatten to iterate easily

for idx, (A, a) in enumerate(zip(A_list,a_list)):
    x, u_matrix = disp_eq(A, a)

    ax = axes[idx]
    
    # Plot each time step on the current subplot
    for dt in selected_time:
        ax.plot(x, u_matrix[:, dt], label=f't = {dt}')
    
    ax.set_title(f'Parameters: A={A}, a={a}', fontsize=12)
    ax.grid(True, linestyle='--', alpha=0.6)
    ax.legend(loc='upper right', fontsize=9)

# Add global labels
fig.suptitle('Dispersion equation', fontsize=16, fontweight='bold')
fig.text(0.5, 0.04, 'Space (x)', ha='center', fontsize=14)
fig.text(0.04, 0.5, 'u(x,t)', va='center', rotation='vertical', fontsize=14)

plt.tight_layout(rect=[0.05, 0.05, 0.95, 0.95])
plt.savefig('figures/disp_eq2a_-g1e-3')
plt.show()