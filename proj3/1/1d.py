import numpy as np
import matplotlib.pyplot as plt

def poisson(N,w):
    num_ite = int(1e4)
    psi,S = np.zeros(N),np.zeros(N)
    h = 1/(N-1)
    E_min = -2/5
    delta_psi,delta_E = np.zeros(num_ite),np.zeros(num_ite)
 
    
    for i in range(N):
        S[i] = 6*h*i
    
    for i in range(num_ite):
        for j in range(1,N-1):
            psi[j] = (1-w)*psi[j] + w/2*(psi[j+1] + psi[j-1] + h**2*S[j])
   
        
        E = 0
        sum_psi = 0
        for j in range(1,N):
            E += 1/(2*h)*(psi[j] - psi[j-1])**2 + h*S[j]*psi[j]
            sum_psi += h*abs((j*h)*(1-(j*h)**2) - psi[j])
            
        delta_psi[i] = sum_psi
        delta_E[i] = abs(E - E_min)


    
    return delta_psi,delta_E

epslon = 1e-3
w_array = np.linspace(0 + epslon,2-epslon,6)
N = np.linspace(10,100,10,dtype=int)

for w in w_array:
    for i in N:
        del_psi,del_E = poisson(i,w)