import numpy as np
import matplotlib.pyplot as plt

dt,N = 1e-3,int(1e5)

x0 = [0.39,0.72,1.0,1.52,5.20]  #semi-major axle
#x0 = [0.39,0.72,1.0,1.52,5.20,9.58,19.2,30.1] 
def Runge_Kutta(a,dt,N):

    b = a #Circular initial condition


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
            F3[j] = -xj[j]
            F4[j] = -yj[j]

        x[i+1] = x[i] + (dt/6)*(F1[0]+2*F1[1]+2*F1[2]+F1[3])
        y[i+1] = y[i] + (dt/6)*(F2[0]+2*F2[1]+2*F2[2]+F2[3])
        vx[i+1] = vx[i] + (dt/6)*(F3[0]+2*F3[1]+2*F3[2]+F3[3])
        vy[i+1] = vy[i] + (dt/6)*(F4[0]+2*F4[1]+2*F4[2]+F4[3])


    return x,y

def simulation(a,dt,N):
    x,y,vx,vy = np.zeros(N),np.zeros(N),np.zeros(N),np.zeros(N)
    x[0] = a
    vy[0] = 1/np.sqrt(a)  #Centripetal = gravitational 
    
    # Euler-crommer
    for i in range(N-1):
        r = np.sqrt(x[i]**2 + y[i]**2)
        vx[i+1] = vx[i] - x[i]*dt
        vy[i+1] = vy[i] - y[i]*dt
        x[i+1] = x[i] + vx[i+1]*dt
        y[i+1] = y[i] + vy[i+1]*dt 

    return x,y

fig, (ax1,ax2) = plt.subplots(1,2,figsize=(10,4))
for a in x0:
    x,y = Runge_Kutta(a,dt,N)
    ax1.plot(x,y,label=f'a={a}')
    x2,y2 = simulation(a,dt,N)
    ax2.plot(x2,y2, label=f'a={a}')



# --- Formatting Axis 1 (Left Plot) ---
ax1.set_title('Runge-Kutta Method')
ax1.set_xlabel('x ')
ax1.set_ylabel('y')
ax1.set_aspect('equal') 
ax1.grid(True, linestyle='--', alpha=0.5)
ax1.legend(fontsize='small')

# --- Formatting Axis 2 (Right Plot) ---
ax2.set_title('Euler-Cromer Method')
ax2.set_xlabel('x')
ax2.set_ylabel('y')
ax2.set_aspect('equal') 
ax2.grid(True, linestyle='--', alpha=0.5)
ax2.legend(fontsize='small')


plt.tight_layout() 


plt.savefig('1g_harmonic.png') 
plt.show()
