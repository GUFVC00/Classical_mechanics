import numpy as np
import matplotlib.pyplot as plt

dt,N = 1e-2,int(2e3)
phi_list = np.arange(0,10)
a = 1.52
phi_list2 = np.arange(-10,-1)


def Runge_Kutta(a,dt,N,phi):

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
            F3[j] = -xj[j]/(rj[j]**phi)
            F4[j] = -yj[j]/(rj[j]**phi)

        x[i+1] = x[i] + (dt/6)*(F1[0]+2*F1[1]+2*F1[2]+F1[3])
        y[i+1] = y[i] + (dt/6)*(F2[0]+2*F2[1]+2*F2[2]+F2[3])
        vx[i+1] = vx[i] + (dt/6)*(F3[0]+2*F3[1]+2*F3[2]+F3[3])
        vy[i+1] = vy[i] + (dt/6)*(F4[0]+2*F4[1]+2*F4[2]+F4[3])


    return x,y

for phi in phi_list:
    print(phi)
    x,y = Runge_Kutta(a,dt,N,phi)
    plt.plot(x,y,label=f'phi = {-phi}')
plt.xlabel('x')
plt.ylabel('y')
plt.title('Mars motions for differents types of forces')
plt.grid(True, which="both", ls="--", alpha=0.5)
plt.legend()
plt.tight_layout()
plt.savefig('1h_mars.png')
plt.show()

for phi in phi_list2:
    print(phi)
    x,y = Runge_Kutta(a,dt,N,phi)
    plt.plot(x,y,label=f'phi = {-phi}')
plt.xlabel('x')
plt.ylabel('y')
plt.title('Mars motions for differents types of forces')
plt.grid(True, which="both", ls="--", alpha=0.5)
plt.legend()
plt.tight_layout()
plt.savefig('1h_mars_pospower.png')
plt.show()