import numpy as np
import matplotlib.pyplot as plt

def poisson(N):
    num_ite = int(1e4)
    psi,S = np.zeros(N),np.zeros(N)
    h = 1/(N-1)
    E_min = -2/5
    psi_h,E_array = np.zeros((num_ite,N)),np.zeros(num_ite)
 
    
    for i in range(N):
        S[i] = 6*h*i
    
    for i in range(num_ite):
        for j in range(1,N-1):
            psi[j] = 1/2*(psi[j+1] + psi[j-1] + h**2*S[j])
   
        
        E = 0
        for j in range(1,N):
            E += 1/(2*h)*(psi[j] - psi[j-1])**2 - h*S[j]*psi[j]
            
        psi_h[i,:] = psi.copy()
        E_array[i] = E

    psi_final = psi_h[-1, :]
    E_final = E_array[-1]

    delta_psi = np.zeros(num_ite)
    delta_E = np.zeros(num_ite)
    
    for i in range(num_ite):
        # Calculate the L1 norm error compared to the final numerical state
        delta_psi[i] = np.sum(h * np.abs(psi_final - psi_h[i, :]))
        delta_E[i] = abs(E_array[i] - E_final)


    
    return delta_psi,delta_E
 

N = np.linspace(10,100,10,dtype = int)
lambda_psi_list = []
lambda_E_list = []


for i in N:
    del_psi,del_E = poisson(i)

    valid_psi_idx = np.where((del_psi < 1e-3) & (del_psi > 1e-8))[0]
    fit_psi = np.polyfit(valid_psi_idx, np.log(del_psi[valid_psi_idx]), 1)
    lambda_psi = -fit_psi[0]
       
    # Find indices for Energy decay
    # We ignore the very end where E might exactly equal E_final causing log(0)
    valid_E_idx = np.where((del_E < 1e-3) & (del_E > 1e-12))[0]
    fit_E = np.polyfit(valid_E_idx, np.log(del_E[valid_E_idx]), 1)
    lambda_E = -fit_E[0]
    
    lambda_E_list.append(lambda_E)
    lambda_psi_list.append(lambda_psi)

# ---------------------------------------------------------
# Plotting the dependence of lambda on N
# ---------------------------------------------------------
plt.figure(figsize=(8, 5))
plt.plot(N, lambda_E_list, 'o-', label=r'$\lambda_E$ (Energy Decay Rate)')
plt.plot(N, lambda_psi_list, 's-', label=r'$\lambda_\psi$ ($\psi$ Decay Rate)')

plt.xlabel('Grid Size ($N$)')
plt.ylabel(r'Decay Rate ($\lambda$)')
plt.title(r'Dependence of Convergence Rate ($\lambda$) on Discretization ($N$)')
plt.legend()
plt.grid(True)
plt.savefig('figures/1c2')
plt.show()