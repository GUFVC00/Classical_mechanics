import numpy as np
import matplotlib.pyplot as plt

def leapfrog():
    N = int(1e2)
    M = int(1e4)
    u = np.zeros((N,M))
    x = np.linspace(0,1,N)
    u[:,0] = np.sin(2*np.pi*x)
    epslon = 1e-1
    dt = 1e-2
    dx = 1/N
    beta = epslon*(dt/dx)
    for j in range(1,N-1):
        u[j,1] = u[j,0] - beta*(u[j+1,0]**2 - u[j-1,0]**2)
    for i in range(1,M-1):
        for j in range(1,N-1):
            u[j,i+1] = u[j,i-1] - (1/2)*beta*(u[j+1,i]**2 - u[j-1,i]**2)
    return x,u 

def plot_time_instants(x,u, time_steps):
    plt.figure(figsize = (10,8))
    for dt in time_steps:
        plt.plot(x, u[:, dt], label =f'time step = {dt}')

    plt.title('Leap Frog method')
    plt.xlabel('Space (x)')
    plt.ylabel('u(x,t)')
    plt.legend()
    plt.grid(True)
    plt.savefig('figures/1b_leap')
    plt.show()

x, u_matrix = leapfrog()
selected_time = [0,20,50,80,150,300]
plot_time_instants(x,u_matrix,selected_time)

def lax_w():
    N = int(1e2)
    M = int(1e4)
    u = np.zeros((N,M))
    x = np.linspace(0,1,N)
    u[:,0] = np.sin(2*np.pi*x)
    epslon = 1e-1
    dt = 1e-2
    dx = 1/N
    beta = epslon*(dt/dx)
    for i in range(M-1):
        for j in range(1,N-1):
            u[j,i+1] = u[j,i] - (1/4)*beta*(u[j+1,i]**2 - u[j-1,i]**2) +(
            (1/8)*beta**2*((u[j+1,i] + u[j,i])*(u[j+1,i]**2 - u[j,i]**2) - (u[j,i] + u[j-1,i])*(u[j,i]**2 + u[j-1,i]**2)))

    return x,u

def plot_time_instants_lax(x,u, time_steps):
    plt.figure(figsize = (10,8))
    for dt in time_steps:
        plt.plot(x, u[:, dt], label =f'time step = {dt}')

    plt.title('Lax Wendroff method')
    plt.xlabel('Space (x)')
    plt.ylabel('u(x,t)')
    plt.legend()
    plt.grid(True)
    plt.savefig('figures/1b_lax')
    plt.show()

xl, u_matrix_l = lax_w()
selected_time_l = [0,20,50,80,150,300]
plot_time_instants_lax(xl,u_matrix_l,selected_time_l)