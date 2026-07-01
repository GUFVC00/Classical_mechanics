import numpy as np
import matplotlib.pyplot as plt

dt = 1e-4
a = 0.39
e = 0.206
alpha = np.logspace(-2,-8,7)


def Runge_Kutta(a,dt,e,alpha):

    T = 2*np.pi*a**(3/2)
    total_time = 10*T
    N = int(total_time/dt)
    

    x,y,vx,vy = np.zeros(N),np.zeros(N),np.zeros(N),np.zeros(N)
    x[0] = (1+e)*a
    vy[0] = np.sqrt((1-e)/(a*(1+e)))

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
            F3[j] = -(xj[j]/rj[j]**3)*(1 + alpha/rj[j]**2)
            F4[j] = -(yj[j]/rj[j]**3)*(1 + alpha/rj[j]**2)

        x[i+1] = x[i] + (dt/6)*(F1[0]+2*F1[1]+2*F1[2]+F1[3])
        y[i+1] = y[i] + (dt/6)*(F2[0]+2*F2[1]+2*F2[2]+F2[3])
        vx[i+1] = vx[i] + (dt/6)*(F3[0]+2*F3[1]+2*F3[2]+F3[3])
        vy[i+1] = vy[i] + (dt/6)*(F4[0]+2*F4[1]+2*F4[2]+F4[3])


    return x,y


fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
for j in alpha:
    x,y = Runge_Kutta(a,dt,e,j)
    r = np.sqrt(x**2 + y**2)
    x_p = []
    y_p = []
    for i in range(1,len(r)-1):
        if r[i] < r[i-1] and r[i]<r[i+1]:
            # Quadratic interpolation to find the exact sub-timestep minimum
            # Good improvement in accuracy for very small alpha values
            r1, r2, r3 = r[i-1], r[i], r[i+1]
            offset = 0.5 * (r1 - r3) / (r1 - 2*r2 + r3)
            
            # Interpolate the exact x and y at that offset
            exact_x = x[i] + offset * (x[i+1] - x[i-1]) / 2.0
            exact_y = y[i] + offset * (y[i+1] - y[i-1]) / 2.0
            
            x_p.append(exact_x)
            y_p.append(exact_y)
    
    x_p = np.array(x_p)
    y_p = np.array(y_p)
    
    # Calculate angles
    theta_p = np.arctan2(y_p, x_p)
    theta_p = np.unwrap(theta_p)
    theta_p_d = np.degrees(theta_p)
    theta_p_d = theta_p_d - theta_p_d[0] # Shift to start at 0 degrees
    
    orbits = np.arange(len(theta_p_d))
    
    ax1.plot(x, y, label=f'$\\alpha={j:.1e}$')
    ax2.plot(orbits, theta_p_d, marker='o', label=f'$\\alpha={j:.1e}$')


ax1.set_aspect('equal')
ax1.set_xlabel('x')
ax1.set_ylabel('y')
ax1.set_title(r'Orbits for different $\alpha$')


ax2.set_xlabel('Orbit Number')
ax2.set_ylabel('Perihelion Shift (degrees)')
ax2.set_title('Perihelion Precession over Orbits')
ax2.legend(bbox_to_anchor=(1.05, 1), loc='upper left')

plt.tight_layout()
plt.savefig('figures/2b.png')
plt.show()