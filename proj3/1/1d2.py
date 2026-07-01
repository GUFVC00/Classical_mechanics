import numpy as np
import matplotlib.pyplot as plt

def poisson_omega(N, w):
    num_ite = 2000 
    psi = np.zeros(N)
    S = np.zeros(N)
    h = 1/(N-1)
    
    E_array = np.zeros(num_ite)
    
    for i in range(N):
        S[i] = 6*h*i
        
    for i in range(num_ite):
        for j in range(1, N - 1):
            psi[j] = (1-w)*psi[j] + (w/2)*(psi[j+1] + psi[j-1] + (h**2)*S[j])
            
        # Calculate Energy
        E = 0
        for j in range(1, N):
            E += (1/(2*h))*(psi[j] - psi[j-1])**2 + h*S[j]*psi[j]
            
        E_array[i] = E

    # Difference between consecutive steps
    diff_E = np.abs(np.diff(E_array))
    diff_E = np.clip(diff_E, 1e-15, None)
    
    return diff_E


epslon = 1e-2
w_array = np.linspace(0 + epslon, 2 - epslon, 40) 
N_values = [10, 20, 40, 80, 100] 
w_star_list = []

plt.figure(figsize=(9, 6))

for N in N_values:
    lambda_E_list = []
    
    for w in w_array:
        diff_E = poisson_omega(N, w)
        converged_idx = np.where(diff_E < 1e-13)[0]
        
        if len(converged_idx) > 0:
            k_end = converged_idx[0] # Measure right up to the finish line
        else:
            k_end = len(diff_E) - 10 # If it never finishes, measure to the end
            
        k_start = 10
        
        # Calculate the pure Macro Slope
        if k_end > k_start + 5: 
            lambda_E = -(np.log(diff_E[k_end]) - np.log(diff_E[k_start])) / (k_end - k_start)
        else:
            # Failsafe if it converged almost instantly
            lambda_E = -(np.log(diff_E[k_end]) - np.log(diff_E[0])) / (k_end + 1)
            
        lambda_E_list.append(lambda_E)

    # Find the index of the highest lambda
    best_idx = np.argmax(lambda_E_list)
    
   
    best_w = w_array[best_idx]
    w_star_list.append(best_w)
        
    # Plot the curve for this specific N
    plt.plot(w_array, lambda_E_list, 'o-', label=f'N = {N}')

# ---------------------------------------------------------
# Plot Formatting
# ---------------------------------------------------------
plt.xlabel(r'Relaxation Parameter ($\omega$)')
plt.ylabel(r'Convergence Speed ($\lambda_E$)')
plt.title(r'Speed of Convergence ($\lambda$) vs Relaxation ($\omega$)')
plt.legend()
plt.grid(True)
plt.savefig('figures/1d1')
plt.show()

# ---------------------------------------------------------
# Plotting w* vs N
# ---------------------------------------------------------
plt.figure(figsize=(8, 5))
plt.plot(N_values, w_star_list, 'o-', color='purple', label=r'Optimal Relaxation ($\omega^*$)')

plt.xlabel('Grid Size ($N$)')
plt.ylabel(r'Optimal Parameter ($\omega^*$)')
plt.title(r'Dependence of Optimal Relaxation Parameter ($\omega^*$) on Discretization ($N$)')
plt.ylim(1.0, 2.0)
plt.legend()
plt.grid(True)
plt.savefig('figures/1d2')
plt.show()