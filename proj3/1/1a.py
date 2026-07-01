import numpy as np
import matplotlib.pyplot as plt


#Fuction that solve the Poisson equation
def poisson(N):
    num_ite = int(1e4)
    psi,S = np.zeros(N),np.zeros(N)
    h = 1/(N-1)
    E_min = -2/5
    delta_E = np.zeros(num_ite)
 
    
    for i in range(N):
        S[i] = 6*h*i
    
    for i in range(num_ite):
        for j in range(1,N-1):
            psi[j] = 1/2*(psi[j+1] + psi[j-1] + h**2*S[j])
        E = 0
        for j in range(1,N):
            E += 1/(2*h)*(psi[j] - psi[j-1])**2 - h*S[j]*psi[j]
        delta_E[i] = abs(E - E_min)

    
    return delta_E

N = np.linspace(10,100,10,dtype = int)
plt.figure(figsize=(10,5))
for i in N:
    del_E = poisson(i)

    plt.plot(del_E,label = f'N = {i}')

plt.xlabel('Iterations')
plt.ylabel('Energy Difference (Delta E)')
plt.title('Convergence of 1D Poisson Solver')
plt.yscale('log') 
plt.legend()
plt.grid(True)
plt.savefig('figures/1a')
plt.show()
