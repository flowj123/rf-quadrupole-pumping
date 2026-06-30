# -*- coding: utf-8 -*-
"""
Created on Tue Jul  2 19:05:38 2019

@author: schwarz
"""

import numpy as np
from scipy.constants import e as elCharge
from scipy import special
from impedance_scenario import scenario

from blond.input_parameters.ring import Ring
from blond.input_parameters.rf_parameters import RFStation
from blond.beam.beam import Proton


def deltafsOverfs(tauHat, omega_rf):
    """ Returns (fs0- fs) / fs0
    """
    return (omega_rf*tauHat/4)**2


def G(x):
    try:
        G = np.zeros(len(x))
        for it, chi in enumerate(x):
            G[it] = chi * np.min(1/special.jn([1,2,3,4],np.pi*chi)**2)
    except TypeError:
        G = x * np.min(1/special.jn([1,2,3,4],np.pi*x)**2)
    return G

def deltaEOverE(tauHat, ring, rf_station):
    # tauHaut wrt. synchronous phase at t_rf/2
    eta = np.abs(ring.eta_0[0,0])
    En = ring.energy[0,0]  # [eV]
    beta = ring.beta[0,0]
    omega_rf = rf_station.omega_rf[0,0]
    Vrf = rf_station.voltage[0,0]
    h = rf_station.harmonic[0,0]
    
#    return np.sqrt(2*beta**2 * 1*Vrf * np.cos(omega_rf*tauHat/2)**2 
#                   / (np.pi*h*eta*En))
    return np.sqrt(2*beta**2 * 1*Vrf * np.sin(omega_rf*tauHat/2)**2 
                   / (np.pi*h*eta*En))


def nth_cbi(Rsh, fr, ring, rf_station, tau=2.8e-9, M=924, F=0.3):
    eta = np.abs(ring.eta_0[0,0])
    En = ring.energy[0,0]  # [eV]
    beta = ring.beta[0,0]
    omega_rf = rf_station.omega_rf[0,0]
    f0 = ring.f_rev[0]
        
    return eta*En/(elCharge*f0*Rsh*M*beta**2) * deltaEOverE(tau/2,ring,rf_station)**2 \
        * deltafsOverfs(tau/2,omega_rf) * F/(f0*tau) * G(fr*tau)

def nth_lld(Rsh, fr, Q, ring, rf_station, tau=2.8e-9, M=924, F=0.3):
    eta = np.abs(ring.eta_0[0,0])
    En = ring.energy[0,0]  # [eV]
    beta = ring.beta[0,0]
    omega_rf = rf_station.omega_rf[0,0]
    f0 = ring.f_rev[0]
    
    return eta*En/(elCharge*beta**2) * (Q/Rsh) * (fr/f0) * deltaEOverE(tau/2,ring,rf_station)**2 \
        * deltafsOverfs(tau/2,omega_rf) * tau

# Ring parameters SPS
circumference = 6911.5038 # Machine circumference [m]
sync_momentum = 25.92e9 # SPS momentum at injection [eV/c]
optics = 'Q20'
if optics == 'Q20':
    gamma_transition = 17.95142852  # Q20 Transition gamma
elif optics == 'Q22':
    gamma_transition = 20.071  # Q22 Transition gamma
elif optics == 'Q26':
    gamma_transition = 22.8 # Q26 Transition gamma
else:
    raise RuntimeError('No gamma_transition specified')
momentum_compaction = 1./gamma_transition**2  # Momentum compaction array

ring = Ring(circumference, momentum_compaction, sync_momentum, Proton(),
            n_turns=1)
tRev = ring.t_rev[0]

rf_station = RFStation(ring, 4620, 4.5e6, 0, n_rf=1)
t_rf = rf_station.t_rf[0,0]

ncbithpr = 300  # nCBIthresholdPrintThreshold
nlldthpr = 500  # nLLDthresholdPrintThreshold


#modelStr = 'postLS2_SPS_flatTop'
modelStr = 'futurePostLS2_SPS_new800Model'
#modelStr = 'present2018_SPS_new800Model'
impScenario = scenario(modelStr+'.txt')

titleStr = modelStr + ' impedance model'
checksumStr = 'checksum: ' + impScenario.checksumStr
print(titleStr)
print(checksumStr)

nSources = 0
for impSource in impScenario.table_impedance:
    if impSource['type'] != 'inputtable':  # fr of inputtable is not resonant frequency
        nSources += len(impSource['fr'])

resFreqs = np.zeros(nSources)
Rshs = np.zeros_like(resFreqs)
Qs = np.zeros_like(resFreqs)
ncbis = np.zeros_like(resFreqs)
nllds = np.zeros_like(resFreqs)

sourceIt = 0
files = []
for impSource in impScenario.table_impedance:
    if impSource['type'] == 'resonator':  # fr of inputtable is not resonant frequency
        for it, fr in enumerate(impSource['fr']):
            resFreqs[sourceIt] = fr[0]/1e9
            Rshs[sourceIt] = impSource['Rsh'][it][0]
            Qs[sourceIt] = impSource['Q'][it][0]
            if Qs[sourceIt] > 500:
                ncbis[sourceIt] = nth_cbi(Rshs[sourceIt], resFreqs[sourceIt]*1e9,
                                         ring, rf_station)/1e10
                nllds[sourceIt] = np.nan
            elif Qs[sourceIt] < 5:
                ncbis[sourceIt] = np.nan
                nllds[sourceIt] = nth_lld(Rshs[sourceIt], resFreqs[sourceIt]*1e9,
                                         Qs[sourceIt], ring, rf_station)/1e11
            else:
                ncbis[sourceIt] = np.nan
                nllds[sourceIt] = np.nan
                
            files +=[impSource['file']]
            sourceIt += 1
    if impSource['type'] == 'twc':
        for it, fr in enumerate(impSource['fr']):
            resFreqs[sourceIt] = fr[0]/1e9
            Rshs[sourceIt] = impSource['Rsh'][it][0]
            Qs[sourceIt] = -1
            ncbis[sourceIt] = nth_cbi(Rshs[sourceIt], resFreqs[sourceIt]*1e9,
                                     ring, rf_station)/1e10
            nllds[sourceIt] = np.nan
            files += [impSource['file']]
            sourceIt += 1

legendStr = 'fr / GHz   R/kOhm \tQ \tR/Q \tn_CBI /a.u. \tn_LLD /1e11 \tfile'
print(legendStr)
lines = [titleStr, checksumStr, legendStr]
sortIndex = np.argsort(resFreqs)
for frIt, fr in enumerate(np.sort(resFreqs)):
    string = f'{fr:1.6f}'
    ind = sortIndex[frIt]
    string += f'\t{Rshs[ind]/1e3:1.0f}'
    if Qs[ind]  > 0:
        string += f'\t{Qs[ind]:1.1f}'
        string += f'\t{Rshs[ind] / Qs[ind]:1.0f}'
    else:
        string += '\t\t'
    if ncbis[ind] < ncbithpr:
        string += f'\t\t{ncbis[ind]:1.0f}'
    else:
        string += '\t\t'
    if nllds[ind] < nlldthpr:
        string += f'\t\t{nllds[ind]:1.0f}'
    else:
        string += '\t\t'
    string += f'\t{files[ind]}'
    lines += [string]
    print(string)

with open('./'+modelStr+'.txt','w') as file:
    for line in lines:
        file.write(line+'\n')

lines = [titleStr, checksumStr]

typeStr = 'file names included:'
lines += [typeStr]
for element in impScenario.table_impedance:
    string = element['file']
    lines += [string]
    print(element['file'])

typeStr = 'Largest R_shunt:'
print(typeStr)
lines += [typeStr, legendStr]
sortIndex = np.argsort(Rshs)[::-1]
for ind in sortIndex[:10]:
    string = f'{resFreqs[ind]:1.6f}'
    string += f'\t{Rshs[ind]/1e3:1.0f}'
    if Qs[ind]  > 0:
        string += f'\t{Qs[ind]:1.1f}'
        string += f'\t{Rshs[ind] / Qs[ind]:1.0f}'
    else:
        string += '\t\t'
    if ncbis[ind] < ncbithpr:
        string += f'\t\t{ncbis[ind]:1.0f}'
    else:
        string += '\t\t'
    if nllds[ind] < nlldthpr:
        string += f'\t\t{nllds[ind]:1.0f}'
    else:
        string += '\t\t'

    string += f'\t{files[ind]}'
    lines += [string]
    print(string)

typeStr = 'Largest R/Q'
lines += [typeStr, legendStr]
sortIndex = np.argsort(Rshs/Qs)[::-1]
for ind in sortIndex[:10]:
    string = f'{resFreqs[ind]:1.6f}'
    string += f'\t{Rshs[ind]/1e3:1.0f}'
    if Qs[ind]  > 0:
        string += f'\t{Qs[ind]:1.1f}'
        string += f'\t{Rshs[ind] / Qs[ind]:1.0f}'
    else:
        string += '\t\t'
    if ncbis[ind] < ncbithpr:
        string += f'\t\t{ncbis[ind]:1.0f}'
    else:
        string += '\t\t'
    if nllds[ind] < nlldthpr:
        string += f'\t\t{nllds[ind]:1.0f}'
    else:
        string += '\t\t'

    string += f'\t{files[ind]}'
    lines += [string]
    print(string)

typeStr = 'Largest Q'
lines += [typeStr, legendStr]
sortIndex = np.argsort(Qs)[::-1]
for ind in sortIndex[:10]:
    string = f'{resFreqs[ind]:1.6f}'
    string += f'\t{Rshs[ind]/1e3:1.0f}'
    if Qs[ind]  > 0:
        string += f'\t{Qs[ind]:1.1f}'
        string += f'\t{Rshs[ind] / Qs[ind]:1.0f}'
    else:
        string += '\t\t'
    if ncbis[ind] < ncbithpr:
        string += f'\t\t{ncbis[ind]:1.0f}'
    else:
        string += '\t\t'
    if nllds[ind] < nlldthpr:
        string += f'\t\t{nllds[ind]:1.0f}'
    else:
        string += '\t\t'

    string += f'\t{files[ind]}'
    lines += [string]
    print(string)

typeStr = 'Smallest Q'
lines += [typeStr, legendStr]
sortIndex = np.argsort(Qs)[3:13]
for ind in sortIndex[:10]:
    string = f'{resFreqs[ind]:1.6f}'
    string += f'\t{Rshs[ind]/1e3:1.0f}'
    if Qs[ind]  > 0:
        string += f'\t{Qs[ind]:1.1f}'
        string += f'\t{Rshs[ind] / Qs[ind]:1.0f}'
    else:
        string += '\t\t'
    if ncbis[ind] < ncbithpr:
        string += f'\t\t{ncbis[ind]:1.0f}'
    else:
        string += '\t\t'
    if nllds[ind] < nlldthpr:
        string += f'\t\t{nllds[ind]:1.0f}'
    else:
        string += '\t\t'
        
    string += f'\t{files[ind]}'
    lines += [string]
    print(string)

typeStr = 'Smallest CBI threshold'
lines += [typeStr, legendStr]
sortIndex = np.argsort(ncbis)
for ind in sortIndex[:10]:
    string = f'{resFreqs[ind]:1.6f}'
    string += f'\t{Rshs[ind]/1e3:1.0f}'
    if Qs[ind]  > 0:
        string += f'\t{Qs[ind]:1.1f}'
        string += f'\t{Rshs[ind] / Qs[ind]:1.0f}'
    else:
        string += '\t\t'
    if ncbis[ind] < ncbithpr:
        string += f'\t\t{ncbis[ind]:1.0f}'
    else:
        string += '\t\t'
    if nllds[ind] < nlldthpr:
        string += f'\t\t{nllds[ind]:1.0f}'
    else:
        string += '\t\t'

    string += f'\t{files[ind]}'
    lines += [string]
    print(string)


typeStr = 'Smallest LLD threshold'
lines += [typeStr, legendStr]
sortIndex = np.argsort(nllds)
for ind in sortIndex[:10]:
    string = f'{resFreqs[ind]:1.6f}'
    string += f'\t{Rshs[ind]/1e3:1.0f}'
    if Qs[ind]  > 0:
        string += f'\t{Qs[ind]:1.1f}'
        string += f'\t{Rshs[ind] / Qs[ind]:1.0f}'
    else:
        string += '\t\t'
    if ncbis[ind] < ncbithpr:
        string += f'\t{ncbis[ind]:1.0f}'
    else:
        string += '\t\t'
    if nllds[ind] < nlldthpr:
        string += f'\t{nllds[ind]:1.0f}'
    else:
        string += '\t\t'

    string += f'\t\t{files[ind]}'
    lines += [string]
    print(string)


with open('./'+modelStr+'_major.txt','w') as file:
    for line in lines:
        file.write(line+'\n')
