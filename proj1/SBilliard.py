import numpy as np
import matplotlib.pyplot as plt

R = 1
alpha = 1e-1

x = R/4
y = 0
vx = 0
vy = 0.5

data_x = [x]
data_y = [y]
data_vx = [vx]
data_vy = [vy]
phase_x = []
phase_vx = []

dt = 1e-3


for T in range(200000):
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

    if abs(y)>= R and (abs(x)<= alpha*R):
        vy = -vy
        y = np.sign(y)*R

    data_x.append(x)
    data_y.append(y)
    data_vx.append(vx)
    data_vy.append(vy)


 

    if data_y[T-1]*data_y[T] < 0:
        phase_x.append(x)
        phase_vx.append(vx)


plt.plot(data_x,data_y, '.', markersize = 1)
plt.gca().set_aspect('equal')
plt.title("Position graph")
plt.xlabel("X")
plt.ylabel("Y")
plt.grid(True)
plt.savefig('figures/Pos_st_alp1.png')
plt.show()

plt.plot(phase_x,phase_vx ,marker='o', linestyle='')
plt.title("Phase space")
plt.xlabel("X")
plt.ylabel("Vx")
plt.grid(True)
plt.savefig('figures/phase_st_alp1.png')
plt.show()

