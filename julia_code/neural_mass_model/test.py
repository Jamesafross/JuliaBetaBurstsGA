import numpy as np
import sdeint
import joblib
import time
from numba import njit

time_start = time.time()

print(f"inside python")


sigma_E  = 0.07287025955074761
sigma_I  = 0.07451487530789684
tau_xE   = 43.08972240904601
tau_xI   = 16.57634585168834

kappa_SEE = 3.457023262292048
kappa_SIE = 9.162401550006841
kappa_SEI = 4.116036811579954
kappa_SII = 7.580021632677807

alpha_EE = 0.8716312347910854
alpha_IE = 0.7858902201110145
alpha_EI = 0.7074013180588236
alpha_II = 0.6758805978925855

kappa_VEE = 0.13412806682619052
kappa_VEI = 0.21837627710312157
kappa_VIE = 0.21837627710312157
kappa_VII = 0.23477945688526472

Vsyn_EE = 8.69157699523325
Vsyn_IE = -10.15677899928148
Vsyn_EI = 13.301358773972517
Vsyn_II = -7.150758606552905

Delta_E = 0.34643276878477924
Delta_I = 0.3949792418683084

eta_0E = 2.6072672515253315
eta_0I = 6.131008543871513

tau_E = 16.016347406345307
tau_I = 14.61305863468484


@njit
def FF(z, t):

    rE = z[0]
    vE = z[1]
    rI = z[2]
    vI = z[3]

    KEE = z[4]              # K11 = (1 + tauS11 d/dt)s11       dummy variable
    gEE = z[5]
    KEI = z[6]              # K12 = (1 + tauS12 d/dt)s12       dummy variable
    gEI = z[7]
    KIE = z[8]              # K21 = (1 + tauS21 d/dt)s21       dummy variable
    gIE = z[9]
    KII = z[10]             # K22 = (1 + tauS22 d/dt)s22       dummy variable
    gII = z[11]
    SE = z[12]
    SI = z[13]
    param1 = z[14]
    param2 = z[15]


    dR1dt = (1.0 / tau_E) * (-gEE * rE - gEI * rE - kappa_VEE * rE - kappa_VEI * rE + 2.0 * rE * vE + (Delta_E / (tau_E * np.pi)))

    dR2dt = (1.0 / tau_I) * (-gII * rI - gIE * rI - kappa_VIE * rI - kappa_VII * rI + 2.0 * rI * vI + (Delta_I / (tau_I * np.pi)))

    dV1dt = (1.0 / tau_E) * (gEE * (Vsyn_EE - vE) + gEI * (Vsyn_EI - vE) + kappa_VEI * (vI - vE) - (tau_E**2) * (np.pi**2) * (rE**2) + vE**2 + eta_0E + SE)
    
    dV2dt = (1.0 / tau_I) * (gIE * (Vsyn_IE - vI) + gII * (Vsyn_II - vI) + kappa_VIE * (vE - vI) - (tau_I**2) * (np.pi**2) * (rI**2) + vI**2 + eta_0I + SI)


    # Dynamics of synapses (2nd order)
    dK11dt = (-KEE + kappa_SEE*rE)*alpha_EE
    ds11dt = (-gEE + KEE)*alpha_EE

    dK21dt = (-KIE + kappa_SIE*rE)*alpha_IE
    ds21dt = (-gIE + KIE)*alpha_IE

    dK12dt = (-KEI + kappa_SEI*rI)*alpha_EI
    ds12dt = (-gEI+ KEI)*alpha_EI


    dK22dt = (-KII + kappa_SII*rI)*alpha_II
    ds22dt = (-gII + KII)*alpha_II

    dSEdt = -SE/tau_xE
    dSIdt = -SI/tau_xI


    return np.array([dR1dt, dV1dt, dR2dt, dV2dt, dK11dt, ds11dt, dK12dt, ds12dt, dK21dt, ds21dt, dK22dt, ds22dt, dSEdt, dSIdt, 0, 0])

def GG(y, t):
	return np.diag([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,  0.07287025955074761,  0.07451487530789684, 0, 0])



def run(y, func1, func2, t0, tfinal, num):

	steps = (tfinal-t0)*10+1
	tspan = np.linspace(t0, tfinal, steps)[:-1]
	print(f"This is {param1}, {param2}, {num}")


	result = sdeint.itoint(func1, func2, z0, tspan)[:,(1,3,5,7,9,11)][20000:,:][0::10,:]  # Only what's necessary for calculating current, only every tenth value, and add buffer of 2 seconds (2000*10 milliseconds)
	#Calculating current
	s11 = result[:,2]
	s12 = result[:,3]
	s21 = result[:,4]
	s22 = result[:,5]
	V1 = result[:,0]
	V2 = result[:,1]

	# SynE = s11*(vsyn[0,0]-V1) + s12*(vsyn[0,1]-V1)
	# SynI = s21*(vsyn[1,0]-V2) + s22*(vsyn[1,1]-V2)
	# current = SynE + SynI


	np.save(f'{str(param1).replace(".","_")}etae{str(param2).replace(".","_")}etai{num}normal', s11*(vsyn[0,0]-V1) + s12*(vsyn[0,1]-V1) + s21*(vsyn[1,0]-V2) + s22*(vsyn[1,1]-V2))

	#return current



t0 = 0
tfinal = 150000

param1_values = [0]
param2_values = [0]

for param1 in param1_values:
    for param2 in param2_values:
        z0 = [-0.9, -0.4, 0.6, -0.1, 0.1, 0.1, 0.2, 0.2, 0.5, 1, 0.2, 0, 0, 0, param1, param2]
        data = np.arange(0,25,1)
        joblib.Parallel(n_jobs=25)(joblib.delayed(run)(z0, FF, GG, t0, tfinal, x) for x in data)

# param1_values = [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0, 1.05, 1.1, 1.15, 1.2, 1.25, 1.3, 1.35, 1.4, 1.45, 1.5, 1.55, 1.6, 1.65, 1.7, 1.75, 1.8, 1.85, 1.9, 1.95, 2.0]
# param2_values = [1.55, 1.6, 1.65, 1.7, 1.75, 1.8, 1.85, 1.9, 1.95, 2.0]

# for param1 in param1_values:
#     for param2 in param2_values:
#         z0 = [-0.9, -0.4, 0.6, -0.1, 0.1, 0.1, 0.2, 0.2, 0.5, 1, 0.2, 0, 0, 0, param1, param2]
#         data = np.arange(0,25,1)
#         joblib.Parallel(n_jobs=25)(joblib.delayed(run)(z0, FF, GG, t0, tfinal, x) for x in data)

############################################
# I had current = joblib...............

#Hopefully taking that out will save time!!!!!!!!!!!!!!!!!!!!!!
#############################################

time_end = time.time()

print((time_end-time_start)//60, 'm ', 60*(((time_end-time_start)/60)-((time_end-time_start)//60)), 's')