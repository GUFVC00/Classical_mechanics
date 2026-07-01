import numpy as np
import matplotlib.pyplot as plt

N,dt = int(3e3),1e-2

x0 = 1.0 #semi-major axle

def simulation(a,dt,N):
    x,y,vx,vy,E = np.zeros(N),np.zeros(N),np.zeros(N),np.zeros(N),np.zeros(N)
    x[0] = a
    vy[0] = 1/np.sqrt(a)  #Centripetal = gravitational 
    E[0] = vy[0]**2/2 - 1/x[0]
    # Euler-crommer
    for i in range(N-1):
        r = np.sqrt(x[i]**2 + y[i]**2)
        vx[i+1] = vx[i] - x[i]*dt/(r**3)
        vy[i+1] = vy[i] - y[i]*dt/(r**3)
        x[i+1] = x[i] + vx[i+1]*dt
        y[i+1] = y[i] + vy[i+1]*dt 
        r_next = np.sqrt(x[i+1]**2 + y[i+1]**2)
        E[i+1] = (vx[i+1]**2 + vy[i+1]**2)/2 - 1/r_next

    return E

def verlet(a,dt,N):
    x,y,E = np.zeros(N),np.zeros(N),np.zeros(N)
    x[0] = a
    vy0 = 1 / np.sqrt(a)
    E[0] = vy0**2/2 - 1/x[0]

    r0 = np.sqrt(x[0]**2 + y[0]**2)
    ax0 = -x[0] / (r0**3)
    ay0 = -y[0] / (r0**3)
    
  
    x[1] = x[0]  + ax0 * (dt**2)
    y[1] = y[0] + vy0*dt + ay0 * (dt**2)
 
  

    for i in range(1,N-1):
        r = np.sqrt(x[i]**2 + y[i]**2)
        x[i+1] = 2*x[i] - x[i-1] -(x[i]*dt**2)/(r**3)
        y[i+1] = 2*y[i] - y[i-1] -(y[i]*dt**2)/(r**3)

        vx = (x[i+1] - x[i-1])/(2*dt)
        vy = (y[i+1] - y[i-1])/(2*dt)
        r_next = np.sqrt(x[i+1]**2 + y[i+1]**2)
        E[i] = (vx**2 + vy**2)/2 - 1/r_next

    E[-1] = E[-2]
    return E

E1 = simulation(x0,dt,N)
E2 = verlet(x0,dt,N)
fig, (ax1,ax2 )= plt.subplots(1,2, figsize=(10,4))
ax1.plot(E1, label=f'x0={x0}',color='orange')
ax2.plot(E2, label=f'x0={x0}')
ax2.set_title('Total Energy over Time')
ax2.set_xlabel('Time')
ax2.set_ylabel('Total Energy (E)')
ax2.legend()
ax1.set_title('Total Energy over Time')
ax1.set_xlabel('Time')
ax1.set_ylabel('Total Energy (E)')
ax1.legend()
plt.savefig('figures/1i.png')
plt.show()