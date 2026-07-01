import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d

dt_vals = np.logspace(-4,0,20)
a = 1.0

def euler_cromer(a,dt):
    b = a
    T = 2*np.pi*a**(3/2)
    N = int(T/dt)

    x,y,vx,vy,EME = np.zeros(N),np.zeros(N),np.zeros(N),np.zeros(N),np.zeros(N)
    x[0] = a
    vy[0] = 1/np.sqrt(a)
    EME[0] = vy[0]**2/2 - 1/x[0]

    for i in range(N-1):
        r = np.sqrt(x[i]**2 + y[i]**2)
        vx[i+1] = vx[i] - x[i]*dt/(r**3)
        vy[i+1] = vy[i] - y[i]*dt/(r**3)
        x[i+1] = x[i] + vx[i+1]*dt
        y[i+1] = y[i] + vy[i+1]*dt 
        EME[i+1] = (vx[i+1]**2 + vy[i+1]**2)/2 - 1/(np.sqrt(x[i+1]**2+y[i+1]**2))

    
    x_cliped = np.clip(x,-a,a)  #Guarantee that all value of x are in that range
    y_elipse = b*np.sqrt(1 - (x_cliped/a)**2)

    #Match the sign
    y_elipse *= np.sign(y)

    delta = np.sum(np.abs(y - y_elipse))/(N*b)
    
    return delta,EME

def Runge_Kutta(a,dt):

    b = a #Circular initial condition
    T = 2*np.pi*a**(3/2)
    total_time = T
    N = int(total_time/dt)

    x,y,vx,vy,EMR = np.zeros(N),np.zeros(N),np.zeros(N),np.zeros(N),np.zeros(N)
    x[0] = a
    vy[0] = 1/np.sqrt(a)

    EMR[0] = vy[0]**2/2 - 1/x[0]

    C = np.array([0,1/2,1/2,1])
    
    F1, F2, F3, F4 = np.zeros(4), np.zeros(4), np.zeros(4), np.zeros(4)
    xj,vxj,yj,vyj,rj = np.zeros(4),np.zeros(4),np.zeros(4),np.zeros(4),np.zeros(4)


    for i in range(N-1):
        for j in range(4):

            xj[j] = x[i] + C[j]*dt*F1[j-1]
            yj[j] = y[i] + C[j]*dt*F2[j-1]
            vxj[j] = vx[i] + C[j]*dt*F3[j-1]
            vyj[j] = vy[i] + C[j]*dt*F4[j-1] 
            rj[j] = np.sqrt(xj[j]**2 + yj[j]**2)
    
            F1[j] = vxj[j]
            F2[j] = vyj[j]
            F3[j] = -(xj[j]/rj[j]**3)
            F4[j] = -(yj[j]/rj[j]**3)

        x[i+1] = x[i] + (dt/6)*(F1[0]+2*F1[1]+2*F1[2]+F1[3])
        y[i+1] = y[i] + (dt/6)*(F2[0]+2*F2[1]+2*F2[2]+F2[3])
        vx[i+1] = vx[i] + (dt/6)*(F3[0]+2*F3[1]+2*F3[2]+F3[3])
        vy[i+1] = vy[i] + (dt/6)*(F4[0]+2*F4[1]+2*F4[2]+F4[3])

        EMR[i+1] = (vx[i+1]**2 + vy[i+1]**2)/2 - 1/(np.sqrt(x[i+1]**2+y[i+1]**2))


    x_cliped = np.clip(x,-a,a)  #Guarantee that all value of x are in that range
    y_elipse = b*np.sqrt(1 - (x_cliped/a)**2)

    #Match the sign
    y_elipse *= np.sign(y)

    delta = np.sum(np.abs(y - y_elipse))/(N*b)
    
    return delta, EMR

err = []  
target = 1e-3  
for dt in dt_vals:
    er,_ = euler_cromer(a,dt)
    err.append(er)

#Interpolotion to find dtau_max 
interp_func = interp1d(np.log10(err), np.log10(dt_vals), fill_value="extrapolate")
dt_max_log = interp_func(np.log10(target))
dt_max_val = 10**dt_max_log
print(dt_max_val)

err2 = []  

for dt in dt_vals:
    er2,_ = Runge_Kutta(a,dt)
    err2.append(er2)


#Interpolotion to find dtau_max 
interp_func2 = interp1d(np.log10(err2), np.log10(dt_vals), fill_value="extrapolate")
dt_max_log2 = interp_func2(np.log10(target))
dt_max_val2 = 10**dt_max_log2
print(dt_max_val2)



#PLot for deltas
plt.figure(figsize=(8, 6))
plt.plot(dt_vals, err, 'bo-', label='Euler-Cromer')
plt.plot(dt_vals, err2, 'rs-', label='Runge-Kutta (RK4)')


plt.axhline(target, color='green', linestyle='--', label='Target $\delta = 10^{-3}$')

# Mark the exact dt_max points we found via interpolation
plt.plot(dt_max_val, target, 'o', markersize=12, label=f'Euler dt_max $\\approx$ {dt_max_val:.4f}')
plt.plot(dt_max_val2, target, 'o', markersize=12, label=f'RK4 dt_max $\\approx$ {dt_max_val2:.4f}')

# Set log scales for both axes
plt.xscale('log')
plt.yscale('log')

# Labels and formatting
plt.xlabel(' $\Delta\\tau$')
plt.ylabel(' $\delta$')
plt.title('Error Comparison: Euler-Cromer vs Runge-Kutta')
plt.legend()
plt.grid(True, which="both", ls="--", alpha=0.5)

plt.tight_layout()
plt.savefig('1fDelta_comparission.png')
plt.show()


_,EME = euler_cromer(a,dt_max_val)
_,EMR = Runge_Kutta(a,dt_max_val2)
# Use the same physical time for both simulation
t_euler = np.arange(len(EME)) * dt_max_val
t_rk4 = np.arange(len(EMR)) * dt_max_val2

# 2. Create a better, wider plot
plt.figure(figsize=(10, 5))


plt.plot(t_euler, EME, label=f'Euler-Cromer ($\Delta\\tau \\approx {dt_max_val:.3f}$)')
plt.plot(t_rk4, EMR, 'o-', label=f'Runge-Kutta ($\Delta\\tau \\approx {dt_max_val2:.3f}$)')

# 4. Formatting
plt.xlabel('Physical Time ($\\tau$)')
plt.ylabel('Mechanical Energy')
plt.title('Mechanical Energy Conservation ')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)
plt.savefig('1fTotal_energy.png')
plt.show()