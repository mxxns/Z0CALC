import numpy as np
import matplotlib.pyplot as plt

from math import sqrt, pi

#------------------------------------------------------------------------
#Equations are from https://ieeexplore.ieee.org/abstract/document/883878/
#------------------------------------------------------------------------

#Constants
eta0 = 376.730 #Free space impedance, [Ohms]
mu0 = 4*pi*1e-7 #Vacuum permeability [SI units]
c = 299792458 #Speed of light in free space, [m/s]
epsilon0 = 8.85418782e-12 #Vacuum permittivity [SI units]

#Parameters
epsilonR = 6.7 #Dielectric substrate permittivity, [F/m]
sigma = 3.5e7 #Conductivity [S/m]
W = 18.57e-6 #CPW center conductor width, [um]
G = 125e-6 #CPW gap, [m]
S = W+2*G
L = 43e-6 #CPW length, [m]
t = 600e-9
freqRange = np.linspace(0, 300e9, 500) #Freq. range arrayed
n = 40

brW = 20e-6 #Bridge width, [m]
LCthickN = 1.2e-6 #LC layer thickness, [m]

#Function
def ellipticK(k):
    a = 1.0
    b = sqrt(1 - k**2)

    while abs(a - b) >= 1e-10:
        a, b = (a + b) / 2, sqrt(a * b)

    return pi / (2 * a)

#Calculations
k = W/S
kpr = sqrt(1-k**2)
epsiloneff = (epsilonR + 1)/2

Z0 = (eta0*ellipticK(kpr))/(4*sqrt(epsiloneff)*ellipticK(k)) #Impedance of CPW line, eq[11]
ct = sqrt(epsiloneff)/(c*Z0) #per unit length capacitance, eq[10]
lt = ct*(Z0**2) #per unit length inductance, eq[10]
cb248 = 2.48*epsilon0*brW*W/LCthickN #Bridge capacitance for 2.48 LC permittivity, [F]
cb355 = 3.55*epsilon0*brW*W/LCthickN #Bridge capacitance for 3.55 LC permittivity, [F]
braggF1 = 1/(pi*sqrt(L*lt*(L*ct+cb248)))
delta = (lt*cb248)**2 + 16*(lt*ct)/((2*pi*600e9)**2)
s2 = (-lt*cb248+sqrt(delta))/(2*lt*ct)
braggF2 = 1/(pi*sqrt(s2*lt*(s2*ct+cb248)))

beta = 2*pi*freqRange*sqrt(epsiloneff)/c #Propagation constant, [rad/m], eq[14]
phaseSH = (180/pi)*(2*pi*freqRange)*beta*Z0*(cb248-cb355)*L #Unit cell phase shift in degrees
phaseSHvar = phaseSH*n

resF = 1/(2*pi*sqrt(L*ct*L*lt))

#the two following are from eq[15]
Rs = np.sqrt(pi*freqRange*mu0/sigma)
loss = ((8.686*Rs*sqrt(epsiloneff))/(4*eta0*S*ellipticK(k)*ellipticK(kpr)*(1-k**2)))*((2*S/W)*(pi+np.log((4*pi*W*(1-k))/(t*(1+k)))) + 2*(pi+np.log((4*pi*S*(1-k))/(t*(1+k)))))

print(f"Z0({epsilonR, W, G}) ≈ {Z0} Ohms")
print(f"C_t ≈ {ct} F/m")
print(f"L_t ≈ {lt} H/m")
print(f"C_b248 ≈ {cb248} F")
print(f"C_b355 ≈ {cb355} F")
print(f"f_b ≈ {braggF1/1e9} GHz for {L*1e6} µm long line")
print(f"s_2 = {s2*1e6} µm (positive solution) and braggF2 = {braggF2/1e9} GHz")
print(f"Transmission line resonnance frequency F_r ≈ {resF/1e9} GHz for {L*1e6} µm long and {G*1e6} µm wide line")

# Index of 150 GHz
target_freq = 150e9
idx_150GHz = np.argmin(np.abs(freqRange - target_freq))
x_val = freqRange[idx_150GHz] / 1e9  # in GHz

# ---------------------- Plot: Phase Shift ----------------------
y_val_phase = phaseSH[idx_150GHz]
y_val_phase_var = phaseSHvar[idx_150GHz]

plt.figure(figsize=(10, 5))
plt.plot(freqRange / 1e9, phaseSH, label="Phase Shift for unit cell (°)", color='blue')
plt.plot(freqRange / 1e9, phaseSHvar, label=f"Phase Shift for {n} cells (°)", color='orange')

# Vertical marker at 150 GHz
plt.axvline(x=x_val, color='black', linestyle='--')

# Marker and label for phaseSH
plt.plot(x_val, y_val_phase, 'ko')  
plt.text(x_val + 1, y_val_phase, f"{y_val_phase:.2f}°", color='blue', va='bottom')

# Marker and label for phaseSHvar
plt.plot(x_val, y_val_phase_var, 'ks')  
plt.text(x_val + 1, y_val_phase_var, f"{y_val_phase_var:.2f}°", color='orange', va='bottom')

plt.xlabel("Frequency (GHz)")
plt.ylabel("Phase Shift (degrees)")
plt.title(f"Phase Shift of {L*1e6:.0f} µm CPW Line vs Frequency")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()

# ---------------------- Plot 2: Loss [dB/m] ----------------------
y_val_loss = loss[idx_150GHz]

plt.figure(figsize=(10, 5))
plt.plot(freqRange / 1e9, loss, label="Loss [dB/m]", color='red')
plt.axvline(x=x_val, color='black', linestyle='--')
plt.plot(x_val, y_val_loss, 'ko')  # marker
plt.text(x_val + 1, y_val_loss, f"{y_val_loss:.2f} dB/m", color='black', va='bottom')
plt.xlabel("Frequency (GHz)")
plt.ylabel("Loss [dB/m]")
plt.title("Loss of CPW Line vs Frequency")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()

# ---------------------- Plot 3: Loss of length-long Line [dB] ----------------------
y_val_loss_total = loss[idx_150GHz] * L
y_val_loss_total_n = loss[idx_150GHz] * L * n

plt.figure(figsize=(10, 5))

plt.plot(freqRange / 1e9, loss * L, label=f"Loss of {L*1e6:.0f} µm line [dB]", color='green')

plt.plot(freqRange / 1e9, loss * L * n, 
         label=f"Loss of {L*1e6:.0f} × {n} µm line [dB] (length = {L*1e6*n:.0f} µm)", 
         color='purple')

plt.axvline(x=x_val, color='black', linestyle='--')

plt.plot(x_val, y_val_loss_total, 'ko') 
plt.text(x_val + 1, y_val_loss_total, f"{y_val_loss_total:.4f} dB", color='black', va='bottom')

plt.plot(x_val, y_val_loss_total_n, 'ro') 
plt.text(x_val + 1, y_val_loss_total_n, f"{y_val_loss_total_n:.4f} dB (x{n})", color='red', va='bottom')

plt.xlabel("Frequency (GHz)")
plt.ylabel("Loss [dB]")
plt.title("Loss of CPW Line vs Frequency")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()