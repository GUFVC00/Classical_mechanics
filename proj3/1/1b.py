import numpy as np
import matplotlib.pyplot as plt



def poisson(N):
    num_ite = int(1e4)
    psi,S = np.zeros(N),np.zeros(N)
    h = 1/(N-1)
    delta_psi = np.zeros(num_ite)
 
    
    for i in range(N):
        S[i] = 6*h*i
    
    for i in range(num_ite):
        for j in range(1,N-1):
            psi[j] = 1/2*(psi[j+1] + psi[j-1] + h**2*S[j])
   
        sum_psi = 0
        for j in range(1,N):
            sum_psi += h*abs((j*h)*(1-(j*h)**2) - psi[j])
            
        delta_psi[i] = sum_psi

    
    return delta_psi

N = np.linspace(10,100,10,dtype = int)

for i in N:
    del_psi = poisson(i)

    plt.plot(del_psi,label = f'N = {i}')

plt.xlabel('Iterations')
plt.ylabel('Psi deviation')
plt.title('Convergence of 1D Poisson Solver')
plt.yscale('log') 
plt.legend()
plt.grid(True)
plt.savefig('figures/1b')
plt.show()