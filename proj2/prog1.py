import numpy as np
import matplotlib.pyplot as plt

N,dt = int(5e5),1e-2

x0 = [0.39,0.72,1.0,1.52,5.20,9.58,19.2,30.1]  #semi-major axle

def simulation(a,dt,N):
    x,y,vx,vy = np.zeros(N),np.zeros(N),np.zeros(N),np.zeros(N)
    x[0] = a
    vy[0] = 1/np.sqrt(a)  #Centripetal = gravitational 
    
    # Euler-crommer
    for i in range(N-1):
        r = np.sqrt(x[i]**2 + y[i]**2)
        vx[i+1] = vx[i] - x[i]*dt/(r**3)
        vy[i+1] = vy[i] - y[i]*dt/(r**3)
        x[i+1] = x[i] + vx[i+1]*dt
        y[i+1] = y[i] + vy[i+1]*dt 

    return x,y


for a in x0:
    x,y = simulation(a,dt,N)
    plt.plot(x,y, label=f'x0={a}')

plt.axis('equal')
plt.legend()
plt.savefig('figures/1b.png')
plt.show()