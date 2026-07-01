import numpy as np
import matplotlib.pyplot as plt


def circular(x,y,vx,vy,R,dt):
    x += vx*dt 
    y += vy*dt

    norm = np.sqrt( x**2 + y**2)

    if norm >= R:
        nx = x/norm
        ny = y/norm
        vdotn = vx*nx + vy*ny
        vx = vx - 2*vdotn*nx
        vy = vy - 2*vdotn*ny

    return x,y,vx,vy

R = 1

vx = 0
vy = 0.5 #random.random()
vx2 = 0
vy2 = 0.5

dx = 1e-4
x = R/2 #random.random()
y = 0
x2 = x + dx
y2 = y



dt = 5e-4

delta_r = []
vT = []
tot = int(2e5)
for T in range(tot):
    x,y,vx,vy  = circular(x,y,vx,vy,R,dt)
    x2,y2,vx2,vy2 = circular(x2,y2,vx2,vy2,R,dt)
    dr = np.sqrt((x-x2)**2 + (y-y2)**2)
    delta_r.append(dr/R)
    vT.append(np.sqrt(vx**2 + vy**2)*T*dt)
    
 




plt.plot(vT,delta_r, marker='o', linestyle='-')
plt.title("Position graph")
plt.xlabel("vT/R")
plt.ylabel("dr/R")
plt.grid(True)
plt.savefig("figures/dr4_circ_x2.png")
plt.show()
