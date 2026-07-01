import numpy as np
import matplotlib.pyplot as plt

def Runge_Kutta(a, dt, Jf):
    eM = 0.206
    T = 2 * np.pi * a**(3/2)
    total_time = 5 * T
    N = int(total_time / dt)
    alpha = 1e-2
    
    mT = 5.97 * 1e24
    mS = 3.33 * 1e5 * mT
    mJup = 318 * mT
    mJ = mJup * Jf

    xM, yM, vxM, vyM = np.zeros(N), np.zeros(N), np.zeros(N), np.zeros(N)
    
    C = np.array([0, 1/2, 1/2, 1])
    F1M, F2M, F3M, F4M = np.zeros(4), np.zeros(4), np.zeros(4), np.zeros(4)
    xjM, vxjM, yjM, vyjM = np.zeros(4), np.zeros(4), np.zeros(4), np.zeros(4)


    xM[0] = (1 + eM) * a * 0.39
    yM[0] = 0.0
    vxM[0] = 0.0
    vyM[0] = np.sqrt((1 - eM) / (a * 0.39 * (1 + eM)))
    
  
    R_ring = 5.2
    mass_ratio = mJ / mS

    for i in range(N-1):
        for j in range(4):
     
            xjM[j] = xM[i] + C[j] * dt * F1M[j-1]
            yjM[j] = yM[i] + C[j] * dt * F2M[j-1]
            vxjM[j] = vxM[i] + C[j] * dt * F3M[j-1]
            vyjM[j] = vyM[i] + C[j] * dt * F4M[j-1]
            
       
            rM = np.sqrt(xjM[j]**2 + yjM[j]**2)
            
            F1M[j] = vxjM[j]
            F2M[j] = vyjM[j]

            z = rM / R_ring
                      
            A_ring = (mass_ratio / (2 * R_ring**2)) * (z + (9/8)*z**3 + (75/64)*z**5 + (1225/1024)*z**7)
            
            F3M[j] = - (xjM[j] / rM**3) * (1 + alpha / rM**2) + A_ring * (xjM[j] / rM)
            F4M[j] = - (yjM[j] / rM**3) * (1 + alpha / rM**2) + A_ring * (yjM[j] / rM)

        xM[i+1] = xM[i] + (dt / 6) * (F1M[0] + 2*F1M[1] + 2*F1M[2] + F1M[3])
        yM[i+1] = yM[i] + (dt / 6) * (F2M[0] + 2*F2M[1] + 2*F2M[2] + F2M[3])
        vxM[i+1] = vxM[i] + (dt / 6) * (F3M[0] + 2*F3M[1] + 2*F3M[2] + F3M[3])
        vyM[i+1] = vyM[i] + (dt / 6) * (F4M[0] + 2*F4M[1] + 2*F4M[2] + F4M[3])

    return xM, yM

a = 1
dt = 1e-4

Jupiter_mass = np.array([i for i in range(10, 60, 10)])
fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 5))

precession_rates = []

for Jf in Jupiter_mass:
    print(f"Calculating for Jf = {Jf}")
    xM, yM = Runge_Kutta(a, dt, Jf)
    
    r = np.sqrt(xM**2 + yM**2)
    x_p = []
    y_p = []
    
    for i in range(1, len(r)-1):
        if r[i] < r[i-1] and r[i] < r[i+1]:
            r1, r2, r3 = r[i-1], r[i], r[i+1]
            offset = 0.5 * (r1 - r3) / (r1 - 2*r2 + r3)
            
            exact_x = xM[i] + offset * (xM[i+1] - xM[i-1]) / 2.0
            exact_y = yM[i] + offset * (yM[i+1] - yM[i-1]) / 2.0
            
            x_p.append(exact_x)
            y_p.append(exact_y)
    
    x_p = np.array(x_p)
    y_p = np.array(y_p)
    

    theta_p = np.arctan2(y_p, x_p)
    theta_p = np.unwrap(theta_p)
    theta_p_d = np.degrees(theta_p)
    
    if len(theta_p_d) > 0:
        theta_p_d = theta_p_d - theta_p_d[0]
        
    orbits = np.arange(len(theta_p_d))
    
    if len(orbits) > 1:
        rate, intercept = np.polyfit(orbits, theta_p_d, 1) 
    else:
        rate = 0.0 
        
    precession_rates.append(rate)
    
    ax1.plot(xM, yM, label=f"Jf = {Jf}")
    ax2.plot(orbits, theta_p_d, marker='o', markersize=4, label=f'Jf = {Jf}')


ax3.plot(Jupiter_mass, precession_rates, marker='s', color='darkred', linestyle='-', linewidth=2)

ax1.set_xlabel("X Position (AU)")
ax1.set_ylabel("Y Position (AU)")
ax1.set_title("Mercury Precession Space")
ax1.grid(True)
ax1.axis("equal") 

ax2.set_xlabel("Number of Orbits")
ax2.set_ylabel("Precession Angle (Degrees)")
ax2.set_title("Angle Shift per Orbit")
ax2.grid(True)
ax2.legend(loc='upper left') 

ax3.set_xlabel("Jupiter Mass Factor (Jf)")
ax3.set_ylabel("Precession Rate (Degrees/Orbit)")
ax3.set_title("Precession Rate vs. Perturber Mass")
ax3.grid(True)

plt.tight_layout() 
plt.savefig('figures/3d.png')
plt.show()