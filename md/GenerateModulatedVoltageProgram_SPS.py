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


japc.setSelector('SPS.CYCLE.AWAKE_Q20_2024_V1')
gsv10global = japc.getParam('TWC200/TotalVoltage#totalVoltage')

#plt.plot(gsv10global[0], gsv10global[1])
#plt.show() 


# In[5]:

japc.setSelector('')
cyclesFullList = japc.getParam('SPS.INFO/Cycles#list')
#cyclesFullList = [s for s in cyclesFullList if '_NON_MULTIPLEXED_PS' not in s]
cyclesList = japc.getParam('SPS.INFO/LsaContextMapping#users')
cyclesList = japc.getUsers('SPS')
users = japc.getParam('SPS.INFO/LsaContextMapping#users')
drivableContexts = japc.getParam('SPS.INFO/LsaContextMapping#drivableContexts')
#drivableContexts = [s for s in drivableContexts if '_NON_MULTIPLEXED_PS' not in s]

# In[8]:

#japc.setSelector('SPS.CYCLE.AWAKE_Q20_2024_V1')
japc.setSelector('SPS.USER.MD2')
gsv10global = japc.getParam('TWC200/TotalVoltage#totalVoltage')
cTimeStart = 3400 #5500 #3400
cTimeStop = 3450 #5550 #3450
maxRFVoltage = 10
modulationFrequency = 2*373.57*0.8 #452 @15MV #369 @10MV
modulationDepth = 1.0 #0.7 #Shouldn't go to a larger modulation depth than 0.7 as we shouldn't go below 3MV
sampingRate = 20000 
times = np.linspace(0,cTimeStop-cTimeStart,
                    num=int(np.round(sampingRate*(cTimeStop-cTimeStart)/1000)),
                    endpoint = False)
amplitudes = modulationDepth*(np.sin(2*np.pi*modulationFrequency*(times/1000))+1)/2 + (1-modulationDepth)
#plt.plot(times, amplitudes)
#plt.scatter(times, amplitudes)
#plt.show()

print('Number of added points: ' + str(len(times)))
##r13v10global = japc.getParam('PAX.R3V10GLOBAL/Payload#payload') + japc.getParam('PAX.R3V10GLOBAL/Delay#delay')/10000.
times = times + (cTimeStart) #-r13v10global)
amplitudes = amplitudes * maxRFVoltage
### Links with previous function

new_times = np.append(gsv10global[0], times)
new_amplitudes = np.append(gsv10global[1], amplitudes)

sorted_indices = np.argsort(new_times)  # Get the sorted indices for new_times
sorted_times = new_times[sorted_indices]  # Sort new_times using the sorted indices
sorted_amplitudes = new_amplitudes[sorted_indices]  # Sort new_amplitudes using the same indices

# Creating a DataFrame
data = {'Time': sorted_times, 'Amplitude': sorted_amplitudes}
df = pd.DataFrame(data)

# Save to CSV
#df.to_csv('new_global_voltage_1.csv', index=False)

#plt.plot(sorted_times, sorted_amplitudes)
#plt.show() 

new_global_voltage = np.vstack((sorted_times, sorted_amplitudes))
plt.plot(new_global_voltage[0], new_global_voltage[1], 'o-')
plt.show() 
#print(gsv10global)

japc.setSelector('SPS.USER.MD2')
japc.setParam('TWC200/TotalVoltage#totalVoltage', new_global_voltage, checkDims=False)
##
##
### In[ ]:




