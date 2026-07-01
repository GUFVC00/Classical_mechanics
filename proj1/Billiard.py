import numpy as np
import random
import matplotlib.pyplot as plt

R = 1
vx = random.random()
vy = random.random()

x = R/9 #random.random()
y = 0


data_x = [x]
data_y = [y]
data_vx = [vx]
data_vy = [vy]
phase_x = []
phase_vx = []

dt = 1e-3

min = R
tot = 1e5

for T in range(tot):
    x += vx*dt 
    y += vy*dt
    norm2 = x**2 + y**2
    if norm2 >= R**2:
        nx = x/np.sqrt(norm2)
        ny = y/np.sqrt(norm2)
        vdotn = vx*nx + vy*ny
        vx -= 2*vdotn*nx
        vy -= 2*vdotn*ny

    data_x.append(x)
    data_y.append(y)
    data_vx.append(vx)
    data_vy.append(vy)


    if min > np.sqrt(norm2):
        min = np.sqrt(norm2)
 

    if data_y[T-1]*data_y[T] < 0:
        phase_x.append(x)
        phase_vx.append(vx)


plt.plot(data_x,data_y, marker='o', linestyle='-')
plt.gca().set_aspect('equal')
plt.title("Position graph")
plt.xlabel("X")
plt.ylabel("Y")
plt.grid(True)
plt.savefig("figures/Pos_circ_r.png")
plt.show()


plt.plot(phase_x,phase_vx ,marker='o', linestyle='')
plt.gca().set_aspect('equal')
plt.title("Phase space")
plt.xlabel("X")
plt.ylabel("Vx")
plt.grid(True)
plt.savefig("figures/phase_r.png")
plt.show()

print("The minimal distance that the particle reaches to the center is ",min)