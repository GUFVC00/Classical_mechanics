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

R = 1
alpha = 1e-1

x = R/2
y = 0
vx = 0
vy = 0.5

dx = 1e-8
x2 = R/2 + dx
y2 = 0 
vx2 = 0
vy2 = 0.5
v = np.sqrt(vx**2 + vy**2)
dr = []

dt = 1e-3
delta_r = []
vT = []
tot = int(2e5)
for ite in range(tot):
    x,y,vx,vy = stadium(x,y,vx,vy,dt,R,alpha) 
    x2,y2,vx2,vy2 = stadium(x2,y2,vx2,vy2,dt,R,alpha)
    dr = np.sqrt((x-x2)**2 + (y-y2)**2)
    delta_r.append(dr/R)
    vT.append(v*ite*dt/R)

 



y_data = np.log(delta_r)
vT = np.array(vT)
cutoff = 85
mask = vT < cutoff
vTfit = vT[mask]
y_datafit = y_data[mask]
slope, intercept = np.polyfit(vTfit, y_datafit, 1)
best_fit_line = (slope * vTfit) + intercept
plt.plot(vT, y_data, '.', markersize=1, label="Original Data")
plt.plot(vTfit, best_fit_line, 'r-', label=f"Best Fit Line (Slope: {slope:.4f})")


plt.title("Difference of positions")
plt.xlabel("vT/R")
plt.ylabel("log(dr/R)")
plt.grid(True)
plt.legend()

plt.savefig('figures/dr8_s_a5_x2.png')
plt.show()




