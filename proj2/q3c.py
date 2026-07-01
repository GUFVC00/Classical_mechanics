import numpy as np
import matplotlib.pyplot as plt

def Runge_Kutta(a,dt,Jf):
    eM = 0.206
    T = 2*np.pi*a**(3/2)
    total_time = 5*T
    N = int(total_time/dt)
    alpha = 1e-2
    mT = 5.97*1e24
    mS,mM = 3.33*1e5*mT,0.055*mT
    mJup = 318*mT
    mJ = mJup*Jf
  

    xM,yM,vxM,vyM = np.zeros(N),np.zeros(N),np.zeros(N),np.zeros(N)
    xJ,yJ,vxJ,vyJ = np.zeros(N),np.zeros(N),np.zeros(N),np.zeros(N)
    xS,yS,vxS,vyS = np.zeros(N),np.zeros(N),np.zeros(N),np.zeros(N)



    C = np.array([0,1/2,1/2,1])
    
    F1M, F2M, F3M, F4M = np.zeros(4), np.zeros(4), np.zeros(4), np.zeros(4)
    F1J, F2J, F3J, F4J = np.zeros(4), np.zeros(4), np.zeros(4), np.zeros(4)
    F1S, F2S, F3S, F4S = np.zeros(4), np.zeros(4), np.zeros(4), np.zeros(4)
    xjM,vxjM,yjM,vyjM = np.zeros(4),np.zeros(4),np.zeros(4),np.zeros(4)
    xjJ,vxjJ,yjJ,vyjJ = np.zeros(4),np.zeros(4),np.zeros(4),np.zeros(4)
    xjS,vxjS,yjS,vyjS = np.zeros(4),np.zeros(4),np.zeros(4),np.zeros(4)

    rJM,rSM,rSJ = np.zeros(4),np.zeros(4),np.zeros(4)

 
    xM[0] = (1+eM)*a*0.39
    vyM[0] = np.sqrt((1-eM)/(a*0.39*(1+eM)))
    

    
    xJ[0], yJ[0] = 5.2, 0.0 # Jupiter starting on the X axis 
    vxJ[0], vyJ[0] = 0.0, 0.43 # Jupiter initial Y velocity 1/a^0.5

    xS[0] = -(mM * xM[0] + mJ * xJ[0]) / mS
    yS[0] = -(mM * yM[0] + mJ * yJ[0]) / mS
    
    vxS[0] = -(mM * vxM[0] + mJ * vxJ[0]) / mS
    vyS[0] = -(mM * vyM[0] + mJ * vyJ[0]) / mS


    for i in range(N-1):
        for j in range(4):

            xjM[j] = xM[i] + C[j]*dt*F1M[j-1]
            xjJ[j] = xJ[i] + C[j]*dt*F1J[j-1]
            xjS[j] = xS[i] + C[j]*dt*F1S[j-1]
            yjM[j] = yM[i] + C[j]*dt*F2M[j-1]
            yjJ[j] = yJ[i] + C[j]*dt*F2J[j-1]
            yjS[j] = yS[i] + C[j]*dt*F2S[j-1]
            vxjM[j] = vxM[i] + C[j]*dt*F3M[j-1]
            vxjJ[j] = vxJ[i] + C[j]*dt*F3J[j-1]
            vxjS[j] = vxS[i] + C[j]*dt*F3S[j-1]
            vyjM[j] = vyM[i] + C[j]*dt*F4M[j-1]
            vyjJ[j] = vyJ[i] + C[j]*dt*F4J[j-1] 
            vyjS[j] = vyS[i] + C[j]*dt*F4S[j-1] 
            rSM[j] = np.sqrt((xjM[j] - xjS[j])**2 + (yjM[j]-yjS[j])**2)
            rSJ[j] = np.sqrt((xjJ[j] - xjS[j])**2 + (yjJ[j]-yjS[j])**2)
            rJM[j] = np.sqrt((xjM[j] - xjJ[j])**2 + (yjM[j]-yjJ[j])**2)


    
            F1M[j] = vxjM[j]
            F1J[j] = vxjJ[j]
            F1S[j] = vxjS[j]
            F2M[j] = vyjM[j]
            F2J[j] = vyjJ[j]
            F2S[j] = vyjS[j]

            F3M[j] = - ((xjM[j] - xjS[j])/rSM[j]**3)*(1 + alpha/rSM[j]**2) - (mJ/mS) * ((xjM[j] - xjJ[j])/rJM[j]**3)
            F4M[j] = - ((yjM[j] - yjS[j])/rSM[j]**3)*(1 + alpha/rSM[j]**2) - (mJ/mS) * ((yjM[j] - yjJ[j])/rJM[j]**3)

            # Force on Jupiter (Pulled by Sun, Pulled by Mercury)
            F3J[j] = - ((xjJ[j] - xjS[j])/rSJ[j]**3) - (mM/mS) * ((xjJ[j] - xjM[j])/rJM[j]**3)
            F4J[j] = - ((yjJ[j] - yjS[j])/rSJ[j]**3) - (mM/mS) * ((yjJ[j] - yjM[j])/rJM[j]**3)

            # Force on the Sun (Pulled by Mercury, Pulled by Jupiter)
            F3S[j] = -(mM/mS) * ((xjS[j] - xjM[j])/rSM[j]**3)*(1 + alpha/rSM[j]**2) - (mJ/mS) * ((xjS[j] - xjJ[j])/rSJ[j]**3)
            F4S[j] = -(mM/mS) * ((yjS[j] - yjM[j])/rSM[j]**3)*(1 + alpha/rSM[j]**2) - (mJ/mS) * ((yjS[j] - yjJ[j])/rSJ[j]**3)

        xM[i+1] = xM[i] + (dt/6)*(F1M[0]+2*F1M[1]+2*F1M[2]+F1M[3])
        xJ[i+1] = xJ[i] + (dt/6)*(F1J[0]+2*F1J[1]+2*F1J[2]+F1J[3])
        xS[i+1] = xS[i] + (dt/6)*(F1S[0]+2*F1S[1]+2*F1S[2]+F1S[3])
        yM[i+1] = yM[i] + (dt/6)*(F2M[0]+2*F2M[1]+2*F2M[2]+F2M[3])
        yJ[i+1] = yJ[i] + (dt/6)*(F2J[0]+2*F2J[1]+2*F2J[2]+F2J[3])
        yS[i+1] = yS[i] + (dt/6)*(F2S[0]+2*F2S[1]+2*F2S[2]+F2S[3])
        vxM[i+1] = vxM[i] + (dt/6)*(F3M[0]+2*F3M[1]+2*F3M[2]+F3M[3])
        vxJ[i+1] = vxJ[i] + (dt/6)*(F3J[0]+2*F3J[1]+2*F3J[2]+F3J[3])
        vxS[i+1] = vxS[i] + (dt/6)*(F3S[0]+2*F3S[1]+2*F3S[2]+F3S[3])
        vyM[i+1] = vyM[i] + (dt/6)*(F4M[0]+2*F4M[1]+2*F4M[2]+F4M[3])
        vyJ[i+1] = vyJ[i] + (dt/6)*(F4J[0]+2*F4J[1]+2*F4J[2]+F4J[3])
        vyS[i+1] = vyS[i] + (dt/6)*(F4S[0]+2*F4S[1]+2*F4S[2]+F4S[3])



    return xM,yM


#mJ = 318 mT
a = 1
dt = 1e-4

Jupiter_mass = np.array([i for i in range(10,60,10)])

fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 5))

# List to store the final calculated rates for ax3
precession_rates = []

# 2. Your Loop
for Jf in Jupiter_mass:
    print(f"Calculating for Jf = {Jf}")
    xM, yM = Runge_Kutta(a, dt, Jf)
    r = np.sqrt(xM**2 + yM**2)
    x_p = []
    y_p = []
    
    for i in range(1, len(r)-1):
        if r[i] < r[i-1] and r[i] < r[i+1]:
            # Quadratic interpolation for sub-timestep minimum
            r1, r2, r3 = r[i-1], r[i], r[i+1]
            offset = 0.5 * (r1 - r3) / (r1 - 2*r2 + r3)
            
            exact_x = xM[i] + offset * (xM[i+1] - xM[i-1]) / 2.0
            exact_y = yM[i] + offset * (yM[i+1] - yM[i-1]) / 2.0
            
            x_p.append(exact_x)
            y_p.append(exact_y)
    
    x_p = np.array(x_p)
    y_p = np.array(y_p)
    
    # Calculate angles
    theta_p = np.arctan2(y_p, x_p)
    theta_p = np.unwrap(theta_p)
    theta_p_d = np.degrees(theta_p)
    theta_p_d = theta_p_d - theta_p_d[0] # Shift to start at 0
    
    orbits = np.arange(len(theta_p_d))
    
   
    if len(orbits) > 1:
        rate, intercept = np.polyfit(orbits, theta_p_d, 1) 
    else:
        rate = 0.0 # Fallback in case the simulation was too short to complete an orbit
        
    precession_rates.append(rate)
    
    # Plotting to the first two axes
    ax1.plot(xM, yM, label=f"Jf = {Jf}")
    ax2.plot(orbits, theta_p_d, marker='o', markersize=4, label=f'Jf = {Jf}')


# Plot the collected rates against the Jupiter mass array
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
plt.savefig('figures/3c_full_analysis.png', bbox_inches='tight', dpi=300)
plt.show()

