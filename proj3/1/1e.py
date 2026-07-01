import numpy as np
import matplotlib.pyplot as plt



def poisson(N,w):
    num_ite = int(1e4)
    psi,S = np.zeros(N),np.zeros(N)
    h = 1/(N-1)
    store_psi = np.zeros((num_ite,N))
    l = 20
    epslon = 1e-6
 
    
    for i in range(N):
        S[i] = 6*h*i
    
    for i in range(num_ite):
        for j in range(1,N-1):
            psi[j] = (1-w)*psi[j] + (w/2)*(psi[j+1] + psi[j-1] + (h**2)*S[j])
        store_psi[i] = psi.copy()
        if i >= l:         
            delta_psi = h*np.sum(abs(store_psi[i] - store_psi[i-l]))
            if delta_psi < epslon:

                return i

    
    return num_ite

epslon_w = 1e-2
w_array = np.linspace(0 + epslon_w, 2 - epslon_w, 40) 
N_values = [10, 20, 40, 80, 100] 

plt.figure(figsize=(9, 6))

for N in N_values:
    M_list = []
    for w in w_array:
        M = poisson(N, w)
        M_list.append(M)
    plt.plot(w_array, M_list, 'o-', label=f'N = {N}')

# ---------------------------------------------------------
# Plot Formatting
# ---------------------------------------------------------
plt.xlabel(r'Relaxation Parameter ($\omega$)')
plt.ylabel(r'Number of iterations (M)')
plt.title(r'Speed of Convergence (M) vs Relaxation ($\omega$)')
plt.yscale('log')
plt.legend()
plt.grid(True)
plt.savefig('figures/1e')
plt.show()

