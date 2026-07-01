import numpy as np
import matplotlib.pyplot as plt

dt = 1e-4
a = 0.39
e = 0.206


def Runge_Kutta(a,dt,e):

    T = 2*np.pi*a**(3/2)
    total_time = 10*T
    N = int(total_time/dt)
    alpha = 1e-1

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

x,y = Runge_Kutta(a,dt,e)

perh = []
r = np.sqrt(x**2 + y**2)
for i in range(1,len(r)-1):
    if r[i] < r[i-1] and r[i]<r[i+1]:
        perh.append(i)

x_p = x[perh]
y_p = y[perh]
theta_p = np.arctan2(y_p, x_p)
theta_p = np.unwrap(theta_p)
theta_p_d = np.degrees(theta_p)
theta_p_d = theta_p_d - theta_p_d[0]


orbits = np.arange(len(theta_p_d))

    
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

ax1.plot(x, y, label=f'$\\alpha={a:.1e}$')
ax2.plot(orbits, theta_p_d, marker='o', label=f'$\\alpha={a:.1e}$')


ax1.set_aspect('equal')
ax1.set_xlabel('x')
ax1.set_ylabel('y')
ax1.set_title(r'Orbits')


ax2.set_xlabel('Orbit Number')
ax2.set_ylabel('Perihelion Shift (degrees)')
ax2.set_title('Perihelion Precession over Orbits')

# Create a single legend placed outside of the plots
ax2.legend(bbox_to_anchor=(1.05, 1), loc='upper left')

plt.tight_layout()
plt.savefig('figures/2a.png')
plt.show()