import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d


x0 = [0.39,0.72,1.0,1.52,5.20,9.58,19.2,30.1]  #greater semi-axle

dt_vals = np.logspace(-4,-1,10)  #time steps in range 10^-4 to 10^-1
target = 1e-3

def simulate(a,dt):
    b = a #Circular initial condition
    T = 2*np.pi*a**(3/2)
    total_time = 5*T
    N = int(total_time/dt)

    x,y,vx,vy = np.zeros(N),np.zeros(N),np.zeros(N),np.zeros(N)
    x[0] = a
    vy[0] = 1/np.sqrt(a)   

    # Euler-crommer
    for i in range(N-1):
        r = np.sqrt(x[i]**2 + y[i]**2)
        vx[i+1] = vx[i] - x[i]*dt/(r**3)
        vy[i+1] = vy[i] - y[i]*dt/(r**3)
        x[i+1] = x[i] + vx[i+1]*dt
        y[i+1] = y[i] + vy[i+1]*dt 
    
    x_cliped = np.clip(x,-a,a)  #Guarantee that all value of x are in that range
    y_elipse = b*np.sqrt(1 - (x_cliped/a)**2)

    #Match the sign
    y_elipse *= np.sign(y)

    delta = np.sum(np.abs(y - y_elipse))/(N*b)
    return delta

deltas = {}
dt_max_vals = []
for a in x0:
    errs = []
    for dt in dt_vals:
        er = simulate(a,dt)
        errs.append(er)

    deltas[a] = errs

    #Interpolotion to find dtau_max for each planet
    interp_func = interp1d(np.log10(errs), np.log10(dt_vals), fill_value="extrapolate")
    dt_max_log = interp_func(np.log10(target))
    dt_max_vals.append(10**dt_max_log)



plt.figure(figsize=(12,5))

plt.subplot(1,2,1)
for a in x0:
    plt.plot(dt_vals,deltas[a],marker='o',label=f'a={a}')
plt.axhline(target,color = 'red',linestyle='--',label='Target $\delta = 10^{-3}$')
plt.xscale('log')
plt.yscale('log')
plt.xlabel('$\Delta \\tau$')
plt.ylabel("$\delta$")
plt.title('Planets deviation')
plt.grid(True, which="both", ls="--", alpha=0.5)
plt.legend(fontsize=8)

#Second plot

plt.subplot(1,2,2)
plt.plot(x0, dt_max_vals, 'bo-', label='Measured $\Delta\\tau_{max}$')

# Plot the theoretical a^(3/2) relation for comparison

constant = dt_max_vals[2] / (x0[2]**1.5) # Normalized using a=1.0 
theoretical_dt = [constant * (a**1.5) for a in x0]
plt.plot(x0, theoretical_dt, 'r--', label='$\propto a^{3/2}$')

plt.xscale('log')
plt.yscale('log')
plt.xlabel('Semi-major axis $a$')
plt.ylabel(' $\Delta\\tau_{max}$')
plt.title('Verification of $\Delta\\tau_{max} \propto a^{3/2}$')
plt.grid(True, which="both", ls="--", alpha=0.5)
plt.legend()

plt.tight_layout()

plt.savefig('1c.png')
plt.show()

