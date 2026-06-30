#!/usr/bin/env python
# coding: utf-8

# In[1]:


import numpy as np
import pandas as pd
from matplotlib import pyplot as plt


# In[2]:


import pyjapc
japc = pyjapc.PyJapc(incaAcceleratorName='auto',noSet=False)


# In[3]:


japc.setSelector('CPS.CYCLE.LHC#1b_INDIV_24')
gsv10global = japc.getParam('PA.GSV10GLOBAL/Setting#amplitudes')
gsv10global
plt.plot(gsv10global[0], gsv10global[1])
plt.show() 

# In[4]:


def gfasFunctionScale(gfasFunction, scalingFactor = 1):
    gfasFunctionScaled = []
    for gfasFunctionSegment in gfasFunction:
        gfasFunctionScaled.append([gfasFunctionSegment[0], 
                                   [gfasFunctionSegmentElement*scalingFactor
                                    for gfasFunctionSegmentElement 
                                    in gfasFunctionSegment[1]]])
    return gfasFunctionScaled


# In[5]:


japc.setSelector('')
cyclesFullList = japc.getParam('PS.INFO/Cycles#list')
cyclesFullList = [s for s in cyclesFullList if '_NON_MULTIPLEXED_PS' not in s]
cyclesList = japc.getParam('PS.INFO/LsaContextMapping#users')
cyclesList = japc.getUsers('CPS')
users = japc.getParam('PS.INFO/LsaContextMapping#users')
drivableContexts = japc.getParam('PS.INFO/LsaContextMapping#drivableContexts')
drivableContexts = [s for s in drivableContexts if '_NON_MULTIPLEXED_PS' not in s]


# In[8]:


japc.setSelector('CPS.CYCLE.LHC#1b_INDIV_24')
gsv10global = japc.getParam('PA.GSV10GLOBAL/Setting#amplitudes')
cTimeStart = 1500
cTimeStop = 1533
maxRFVoltage = 200
modulationFrequency = 480
modulationDepth = 0.8
sampingRate = 20000
times = np.linspace(0,cTimeStop-cTimeStart,
                    num=int(np.round(sampingRate*(cTimeStop-cTimeStart)/1000)),
                    endpoint = False)
amplitudes = modulationDepth*(np.cos(2*np.pi*modulationFrequency*(times/1000))+1)/2 + (1-modulationDepth)
plt.plot(times, amplitudes)
plt.scatter(times, amplitudes)
plt.show()
print('Number of added points: ' + str(len(times)))
r13v10global = japc.getParam('PAX.R3V10GLOBAL/Payload#payload') + japc.getParam('PAX.R3V10GLOBAL/Delay#delay')/10000.
times = times + (cTimeStart-r13v10global)
amplitudes = amplitudes * maxRFVoltage
# Links with previous function
times = np.append([gsv10global[-2][0]], times)
times = np.append(times, [cTimeStop-r13v10global])
amplitudes = np.append([gsv10global[-2][1]], amplitudes)
amplitudes = np.append(amplitudes, gsv10global[-2][1][-1])
gsv10global[-2] = [times, amplitudes]
plt.plot(gsv10global[-2][0], gsv10global[-2][1])
plt.show() 
print(gsv10global)
#japc.setSelector('CPS.CYCLE.MD13683_LHC#1b_INDIV_24')
#japc.setParam('PA.GSMD8/Setting#amplitudes', gfasFunctionScale(gsv10global, 0.01), checkDims=False)
#japc.setParam('PA.GSV10GLOBAL/Setting#amplitudes', gsv10global, checkDims=False)


# In[ ]:




