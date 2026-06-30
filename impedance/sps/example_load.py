'''
Example how to use the impedance_scenario file to load the SPS impedance
and use it

'''
from impedance_scenario import scenario, impedance2blond
# BLonD modules to compute total impedance
from beam.profile import Profile, CutOptions
from matplotlib import pyplot as plt
from impedances.impedance import InducedVoltageFreq

            
# create dummy profile; Nyquist frequency 6.4 GHz
profile = Profile(None, CutOptions = CutOptions(cut_left=0, cut_right=5e-9,
                                                n_slices=64))
frequencyResolution = 44e3  # Hz; 44kHz ~ f_rev

modelStr = 'present2018'  # or 'futurePostLS2'

# create scenario; can be any .yaml file that stores the elements
impScenario = scenario(modelStr+'_SPS.txt')

# convert scenario into BLonD model
impModel = impedance2blond(impScenario.table_impedance)
# create object to calculate induced voltage via the 'frequency' method
impFreq = InducedVoltageFreq(None, profile, impModel.impedanceList,
                             frequencyResolution)

plt.figure('impedance', clear=True)
plt.grid()
plt.title(modelStr + ' SPS impedance model')
plt.xlabel('frequency / GHz')
plt.ylabel(r'|Z| / M$\Omega$')
plt.ylim(-0.2,5)
plt.plot(impFreq.freq/1e9, abs(impFreq.total_impedance)*profile.bin_size/1e6)
plt.tight_layout()
ax = plt.gca()
plt.text(1, 0.9, 'checksum: '+impScenario.checksumStr, horizontalalignment='left',
         rotation=-90, size=8,
         verticalalignment='top', transform=ax.transAxes)
