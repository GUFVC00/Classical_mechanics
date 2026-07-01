import numpy as np
import matplotlib.pyplot as plt

dt = 1e-2

x0 = [0.39,0.72,1.0,1.52,5.20,9.58,19.2,30.1]  #semi-major axle

def Runge_Kutta(a,dt):

    b = a #Circular initial condition
    T = 2*np.pi*a**(3/2)
    total_time = T
    N = int(total_time/dt)

    x,y,vx,vy = np.zeros(N),np.zeros(N),np.zeros(N),np.zeros(N)
    x[0] = a
    vy[0] = 1/np.sqrt(a)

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


    return x,y

for a in x0:
    x,y = Runge_Kutta(a,dt)
    plt.plot(x,y,label=f'a={a}')

plt.axis('equal')
plt.legend()
plt.savefig('1e.png')
plt.show()