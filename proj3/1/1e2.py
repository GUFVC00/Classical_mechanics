import numpy as np
import matplotlib.pyplot as plt

def track_psi_deviation(N, w):
    num_ite = int(1e4)
    psi = np.zeros(N)
    S = np.zeros(N)
    h = 1 / (N - 1)
    
    x = np.linspace(0, 1, N)
    exact_psi = x * (1 - x**2)
    
    deviation_history = []
    
    for i in range(N):
        S[i] = 6*h*i
        
    store_psi = np.zeros((num_ite, N))
    l = 20
    
    epslon = 1e-15 
    
    for i in range(num_ite):
        # Update grid
        for j in range(1,N-1):
            psi[j] = (1 - w)*psi[j] + (w/2) * (psi[j+1] + psi[j-1] + (h**2)*S[j])
            
        store_psi[i] = psi.copy()
        
        
        current_deviation = h * np.sum(np.abs(exact_psi - psi))
        deviation_history.append(current_deviation)
        
   
        if i >= l:
            delta_psi_tilde = h * np.sum(np.abs(store_psi[i] - store_psi[i-l]))
            if delta_psi_tilde < epslon:
                break
                
    return deviation_history

# ---------------------------------------------------------
# Generate the Psi Deviation vs Iterations Plot
# ---------------------------------------------------------

N_values = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100] 
w_fixed = 1.0 

plt.figure(figsize=(9, 6))

for N in N_values:
    dev_history = track_psi_deviation(N, w_fixed)
    plt.plot(dev_history, label=f'N = {N}')

# Plot Formatting
plt.xlabel('Iterations')
plt.ylabel(r'Psi deviation ($\delta\psi$)')
plt.title('Convergence of 1D Poisson Solver (Deviation vs Iterations)')
plt.yscale('log') 
plt.legend()
plt.grid(True)
plt.savefig('figures/1e2')
plt.show()