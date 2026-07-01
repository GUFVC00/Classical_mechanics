import numpy as np
import matplotlib.pyplot as plt


def stadium(x,y,vx,vy,dt,R,alpha):

    x += vx*dt 
    y += vy*dt
    dC = (x-alpha*R)**2 + y**2
    dC_l = (x+alpha*R)**2 + y**2

    
    if dC >= R**2 and (x>alpha*R):
         norm = np.sqrt(dC)
         nx = (x - alpha*R)/norm
         ny = y/norm
         vdotn = vx*nx + vy*ny
         vx -= 2*vdotn*nx
         vy -= 2*vdotn*ny
         x = alpha*R + (x-alpha*R)*R/norm
         y = y*R/norm
    
    if dC_l >= R**2 and (x<-alpha*R):
        norm = np.sqrt(dC_l)
        nx = (x + alpha*R)/norm
        ny = y/norm
        vdotn = vx*nx + vy*ny
        vx -= 2*vdotn*nx
        vy -= 2*vdotn*ny
        x = -alpha*R + (x+alpha*R)*R/norm
        y = y*R/norm
    
    if abs(y)> R and (abs(x)<= alpha*R):
        vy = -vy
        y = np.sign(y)*R
    
    return x,y,vx,vy

def lyap(alpha):
    dx = 1e-8
    R = 1
    x = R/4
    y = 0
    vx = 0.6
    vy = 0.8
    x2, y2 = x + dx, y 
    vx2, vy2 = vx, vy 
    tot = int(1e5)
    dt = 1e-3
    sum_log = 0
    for ite in range(tot):
        x,y,vx,vy = stadium(x,y,vx,vy,dt,R,alpha) 
        x2,y2,vx2,vy2 = stadium(x2,y2,vx2,vy2,dt,R,alpha)

    
        if ite % 20 == 0:
            dr = np.sqrt((x-x2)**2 + (y-y2)**2 + (vx-vx2)**2 + (vy-vy2)**2)
            scale = dx/dr
            sum_log += np.log(1/scale)
            x2 = x + (x2 - x) * scale
            y2 = y + (y2 - y) * scale
            vx2 = vx + (vx2 - vx) * scale
            vy2 = vy + (vy2 - vy) * scale
        

        

    slope = sum_log / (tot * dt)
    print('scale = ',scale)
    return slope




alpha = np.linspace(0,0.5,20)
Lyapunov = []

for it in alpha:
    Lyapunov.append(lyap(it))
    print(lyap(it))


plt.plot(alpha, Lyapunov, 'o-', markersize=1,label ='Lyapunov expoent')


plt.title("Lyapunov vs alpha")
plt.xlabel("alpha")
plt.ylabel("lambda")
plt.grid(True)
plt.legend()

plt.savefig('figures/Lyapunov_alpha.png')
plt.show()




