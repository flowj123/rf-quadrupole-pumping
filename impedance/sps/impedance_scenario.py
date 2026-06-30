# coding: utf-8
# Copyright 2017 CERN. This software is distributed under the
# terms of the GNU General Public Licence version 3 (GPL Version 3),
# copied verbatim in the file LICENCE.md.
# In applying this licence, CERN does not waive the privileges and immunities
# granted to it by virtue of its status as an Intergovernmental Organization or
# submit itself to any jurisdiction.
# Project website: http://blond.web.cern.ch/

"""
**Module used to import the SPS impedance scenario and apply wanted modifications**

:Authors: **Joel Repond**, **Markus Schwarz**
"""

from __future__ import division
import numpy as np

from blond.impedances.impedance_sources import TravelingWaveCavity, Resonators, InputTable

import os,inspect
import yaml

import hashlib

def hashOfFile(hash_object, folder_name, file_name):
    """ Computes the hash of a file
    
    It reads the file line-by-line, and adds the hash of line to the 
    hash object. It ignores DocStrings, comments, and empty lines.
    
    Parameters
    ----------
    hash_object : _hashlib.HASH
        hash object to update
    folder_name : str
        folder where the file is located
    file_name : str
        name of file 
    """
    
    inDocString = False  # not in DocString

    with open(folder_name+file_name, 'rb') as file:
        for line in file:
            if line.startswith(b'"""'):
                # switch inDocString when line starts with """
                inDocString = not inDocString
                continue
            if inDocString:
                # ignore lines in DocString
                continue
            # ignore comment lines
            if line.startswith(b'#') or line.startswith(b'!') \
                           or line.startswith(b'%'):
                continue
            # ignore empty lines
            if line.isspace():
                continue
            # ignore comments after a line...
            line = line.partition(b'#')[0]  # ... such as this one
            # strip of trailing white spaces (leading white spaces may matter)
            line = line.rstrip()
            hash_object.update(line)

class handleImpedance(object):
    """Fundamental class defining how to interact with the impedance tables

    This class contains the main methods to import the data from the impedance
    folder and to act on it (damping, frequency shifting)
    
    It contains a list called self.table_impedance which contains dictionaries:
        -- the ['type'] of impedance ('resonator', 'twc', 'inputtable')
        -- the data depending in the type of impedance
    
    The three types of impedance used are as followed:
        -- 'resonator': resonating impedance defined by fr, Rsh and Q.
        -- 'inputtable': raw data table (from CST for example), three column
            containing fr, the frequency, ReZ the real part of Z and ImZ the
            imaginary part of the impedance.
        -- 'twc': theoretical travelling wave cavity impedance, containing fr,
            Rsh and alpha the time constant [1]_.

    Attributes
    ----------
    table_impedance : dict
        contains the impedance data.
    impedanceFolder : str
        root of the impedance folder.
    
    References
    ----------
    .. [1]  "The SPS acceleration system travelling wave drif-tube structure for
            the CERN SPS", G. Dôme, CERN-SPS-ARF-77-11, 1977

    Examples
    --------
    >>> from blabla import blibli
    >>> 
    """

# Init method
# ------------

    def __init__(self, **kwargs):
        self.table_impedance = []

        if 'impedance_folder' in kwargs:
            self.impedanceFolder = kwargs.get('folder')
            if self.impedanceFolder[-1] != '/':
                self.impedanceFolder += '/'
        else:
            self.impedanceFolder = os.path.dirname(os.path.abspath(
                    inspect.getfile(inspect.currentframe())))+'/'
        self.impedanceFolder += 'impedance/'


# Importation method
# -------------------

    def check_Q(self,tableimport):
        """
        This method checks (for a resonator) if Q < 0.5 and rescals everything
        accordingly
        
        Parameters
        ----------
        tableimport : np.array
            imported 3D array containing [fr, Rsh, Q]
        
        Returns
        --------
        tableimport : np.array
            rescaled array if necessary
        """
        if len(tableimport[:,2][tableimport[:,2]<=0.5]) > 0:
            tableimport[:,1][tableimport[:,2]<1.] /= tableimport[:,2][tableimport[:,2]<1.]
            tableimport[:,2][tableimport[:,2]<1.] = 1.
            return tableimport
        else:
            return tableimport    

    def importResonatorFromFile(self,filestr,unitFreq=1e9, unitRsh=1e3,
                                  RshFactor=1.,QFactor=1.):

        """
        This method import the data for resonators from a file and store it in
        table_impedance
        
        Parameters
        ----------
        filestr : str
            path of the corresponding file, relative to impedanceFolder, this
            str is used a key in the table_impedance dictionary to easily find
            your impedance if necessary.
        unitFreq : float
            the frequency must be in Hz
        unitRsh : float
            the shunt impedance must be in Ohm
        RshFactor : float
            used to modify the shunt impedance of the entire file loaded
        QFactor : float
            used to modify the quality factor Q of the entire file loaded

        """

        if not isinstance(filestr,str):
            raise SystemError('The first argument of import_resonator_fromfile must be a string containing the name of the file')
            
        importedFile =  np.atleast_3d(np.loadtxt(self.impedanceFolder + filestr, comments=['!','%']))
        importedFile[:,0] *= unitFreq
        importedFile[:,1] *= unitRsh * RshFactor
        importedFile[:,2] *= QFactor
        self.check_Q(importedFile)
        
        tmpDict = dict()

        tmpDict['file'] = filestr
        tmpDict['fr'] = importedFile[:,0]
        tmpDict['Rsh'] = importedFile[:,1]
        tmpDict['Q'] = importedFile[:,2]
        tmpDict['type'] = 'resonator'
        tmpDict['quantity'] = RshFactor
        
        self.table_impedance += [tmpDict]


    def importInputTableFromFile(self, filestr, unitFreq=1., ZFactor=1.,
                                 ZoverN=False):

        """
        This method import the data from an inputtable in a file and store it in
        table_impedance
        
        Parameters
        ----------
        filestr : str
            path of the corresponding file, relative to impedanceFolder, this
            str is used a key in the table_impedance dictionary to easily find
            your impedance if necessary.
        unitFreq : float
            the frequency must be in Hz
        ZFactor : float
            used to modify the real and imaginary part of the impedance of the 
            entire file loaded
        ZoverN : bool
            If True, assume impedance in table is actually Z/n, so multiply by
            frequency to get impedance Z (also ZFactor should be 1/f_rev)
        """

        if not isinstance(filestr,str):
            raise SystemError('The first argument of import_inputtable must be a string containing the name of the file')

        importedFile =  np.loadtxt(self.impedanceFolder + filestr, comments=['!','%'])
        importedFile[:,0] *= unitFreq
        importedFile[:,1] *= ZFactor
        importedFile[:,2] *= ZFactor
        
        tmpDict = dict()

        tmpDict['file'] = filestr
        tmpDict['fr'] = importedFile[:,0]
        tmpDict['ReZ'] = importedFile[:,1]
        tmpDict['ImZ'] = importedFile[:,2]
        tmpDict['type'] = 'inputtable'
        
        if ZoverN:
            tmpDict['ReZ'] *= tmpDict['fr']
            tmpDict['ImZ'] *= tmpDict['fr']
        
        self.table_impedance += [tmpDict]

        
    def importInputTableFromList(self, thelist, thestr, unitFreq=1., ZFactor=1.):

        """
        This method import an inputtable from a list ([f,ReZ,ImZ]) and store it in
        table_impedance
        
        Parameters
        ----------
        thelist : list
            The list containing the impedance table in the form [freq, ReZ, ImZ]
        thestr : str
            this str is used a key in the table_impedance dictionary to easily find
            your impedance if necessary.
        unitFreq : float
            the frequency must be in Hz
        ZFactor : float
            used to modify the real and imaginary part of the impedance of the 
            entire file loaded
        """

        frequency = thelist[0]*unitFreq
        RealZ = thelist[1]*ZFactor
        ImagZ = thelist[2]*ZFactor
        
        tmpDict = dict()
        
        tmpDict['file'] = thestr
        tmpDict['fr'] = frequency
        tmpDict['ReZ'] = RealZ
        tmpDict['ImZ'] = ImagZ
        tmpDict['type'] = 'inputtable'
        
        self.table_impedance += [tmpDict]

    def importTWCFromFile(self, filestr,unitFreq=1e9, unitRsh=1e3, unitAlpha=1e-6,
                          RshFactor=1.):

        """
        This method import the data for a travelling wave cavity from a file
        and store it in table_impedance
        
        Parameters
        ----------
        filestr : str
            path of the corresponding file, relative to impedanceFolder, this
            str is used a key in the table_impedance dictionary to easily find
            your impedance if necessary.
        unitFreq : float
            the frequency must be in Hz
        unitRsh : float
            the shunt impedance must be in Ohm
        unitAlpha : float
            alpha must be in sec
        RshFactor : float
            used to modify the shunt impedance of the entire file loaded
        """

        if not isinstance(filestr,str):
            raise SystemError('The first argument of import_inputtable must be a string containing the name of the file')

        importedFile =  np.atleast_3d(np.loadtxt(self.impedanceFolder + filestr, comments=['!','%']))
        importedFile[:,0] *= unitFreq
        importedFile[:,1] *= unitRsh * RshFactor
        importedFile[:,2] *= unitAlpha
        
        tmpDict = dict()
        
        tmpDict['file'] = filestr
        
        tmpDict['fr'] = importedFile[:,0]
        tmpDict['Rsh'] = importedFile[:,1]
        tmpDict['alpha'] = importedFile[:,2]
        tmpDict['type'] = 'twc'
        
        self.table_impedance += [tmpDict]

# Method to modify the loaded data
# ---------------------------------

    def move_fr_resonatorOrTWC(self,elID,freq,delta_freq):

        """
        Shift the frequency freq by delta_freq in the data corresponding to key
        
        if freq is a list [f1,f2], all the component between f1 and f2 are shifted
        by delta_freq
        
        Parameters
        ----------
        elID : int
            index of element in self.table_impedance
        freq : float or list
            frequency or boundary between which the frequencies will be shifted.
            The frequency must be in Hz.
        delta_freq : float
            frequency shift.
        """

        frequencyToMove_array = self.table_impedance[elID]['fr']
        
        if isinstance(freq,float):
            frequencyToMove_array[frequencyToMove_array == freq] += delta_freq
            
        elif isinstance(freq,list):
            cond1 = frequencyToMove_array >= freq[0]
            cond2 = frequencyToMove_array <= freq[1]
            
            frequencyToMove_array[cond1*cond2] += delta_freq

    def damp_R_resonatorOrTWC(self,elID,freq,R_factor):

        """
        Multiply the shunt impedance in the data corresponding to key by R_factor
        
        if freq is a list [f1,f2], all the component between f1 and f2 are modify
        
        Parameters
        ----------
        elID : int
            index of element in self.table_impedance
        freq : float or list
            frequency or boundary of freq between which Rsh will be multiplied.
            The frequency must be in Hz.
        R_factor : float
            factor by which the shunt impedance is multiplied.
        """

        frequencyToDamp_array = self.table_impedance[elID]['fr']
        Rshunt_to_damp_array = self.table_impedance[elID]['Rsh']
        
        if isinstance(freq,float):
            Rshunt_to_damp_array[frequencyToDamp_array == freq] *= R_factor
            
        elif isinstance(freq,list):
            cond1 = frequencyToDamp_array >= freq[0]
            cond2 = frequencyToDamp_array <= freq[1]
            
            Rshunt_to_damp_array[cond1*cond2] *= R_factor

    def damp_Q_resonatorOrTWC(self,elID,freq,Q_factor):

        """
        Multiply the Q factor in the data corresponding to key by Q_factor
        
        if freq is a list [f1,f2], all the component between f1 and f2 are modify
        
        Parameters
        ----------
        elID : int
            index of element in self.table_impedance
        freq : float or list
            frequency or boundary of freq between which Q will be multiplied.
            The frequency must be in Hz.
        Q_factor : float
            factor by which the Q factor is multiplied.
        """

        frequencyToDamp_array = self.table_impedance[elID]['fr']
        Q_to_damp_array = self.table_impedance[elID]['Q']
        
        if isinstance(freq,float):
            Q_to_damp_array[frequencyToDamp_array == freq] *= Q_factor
            
        elif isinstance(freq,list):
            cond1 = frequencyToDamp_array >= freq[0]
            cond2 = frequencyToDamp_array <= freq[1]
            
            Q_to_damp_array[cond1*cond2] *= Q_factor


class scenario(handleImpedance):
    
    """Class containing the SPS impedance scenario

    This class creates the specific scenario used in beam dynamics simulations
    in the SPS.
    
    This class inherits of the handleImpedance class which contains the methods
    used to load the data. It reads a .yaml file containing the SPS elements
    and their properties (i.e. number of elements). 

    Parameters
    ----------
    fileName : str
        Name of the .yaml file that contains the elements
    
    Attributes
    ----------
    table_impedance : list
        List containing all the impedance elements

    Examples
    --------
    >>> my_scenario = scenario('present2018_SPS.txt')
    """
    
    def __init__(self, fileName, **kwargs):
        
        self.scenarioFileName = fileName
        
        if 'folder' in kwargs:
            self.baseFolder = kwargs.get('folder')
            if self.baseFolder[-1] != '/':
                self.baseFolder += '/'
        else:
            self.baseFolder = os.path.dirname(os.path.abspath(
                    inspect.getfile(inspect.currentframe())))+'/'
        
        if 'scenario_folder' in kwargs:
            self.scenarioFolder = kwargs.get('scenario_folder')
            if self.scenarioFolder[-1] != '/':
                self.scenarioFolder += '/'
        else:
            self.scenarioFolder = self.baseFolder + 'scenarios/'
        
        if 'impedance_folder' in kwargs:
            self.impedanceFolder = kwargs.get('impedance_folder')
            if self.impedanceFolder[-1] != '/':
                self.impedanceFolder += '/'
        else:
            self.impedanceFolder = self.baseFolder + 'impedance/'
        
        handleImpedance.__init__(self, **kwargs)
        
        # read list containing SPS elements
        with open(self.scenarioFolder+self.scenarioFileName, 'r') as file:
            try:
                self.SPSimpList = yaml.load(file, Loader=yaml.FullLoader)
            except AttributeError:
                self.SPSimpList = yaml.load(file)
        
        # add each element to table_impedance with correct parameters
        for elID, element in enumerate(self.SPSimpList):
            
            quantity = 1  # default one element
            unitFreq = 1e9  # GHz
            unitRsh = 1e3  # kOhm; default for 'resonator' and 'TWC'
            
            if element['type'] == 'resonator':
                
                if 'quantity' in element:
                    quantity = element['quantity'] 
                if 'frequencyUnit' in element:
                    unitFreq = element['frequencyUnit']
                if 'RshuntUnit' in element:
                    unitRsh = element['RshuntUnit']
                if 'Qfactor' in element:
                    Qfactor = element['Qfactor']
                else:
                    Qfactor = 1  # 1
                
                self.importResonatorFromFile(element['file'], RshFactor=quantity,
                     unitFreq=unitFreq, unitRsh=unitRsh, QFactor=Qfactor)
            
            elif element['type'] == 'TWC':
                
                if 'quantity' in element:
                    quantity = element['quantity'] 
                if 'frequencyUnit' in element:
                    unitFreq = element['frequencyUnit']
                if 'RshuntUnit' in element:
                    unitRsh = element['RshuntUnit']
                if 'alphaUnit' in element:
                    unitAlpha = element['alphaUnit']
                else:
                    unitAlpha=1e-6  # micro s
                if 'FBattenuation' in element:
                    FBattenuation = element['FBattenuation']
                else:
                    FBattenuation = 0  # no attenuation by feedback
                
                self.importTWCFromFile(element['file'], unitFreq=unitFreq,
                                       RshFactor=10**(FBattenuation/20.)*quantity,
                                       unitRsh=unitRsh, unitAlpha=unitAlpha)
            
            elif element['type'] == 'table':
                
                if 'frequencyUnit' in element:
                    unitFreq = element['frequencyUnit']
                if 'Zfactor' in element:
                    Zfactor = element['Zfactor']
                else:
                    Zfactor = 1
                if 'ZoverN' in element:
                    ZoverN = element['ZoverN']
                else:
                    ZoverN = False
                
                self.importInputTableFromFile(element['file'],
                      unitFreq=unitFreq, ZFactor=Zfactor, ZoverN=ZoverN)
            else:
                raise RuntimeError(f"Impedance type '{element['type']}' not known!")
                        
            # check if R, Q, or R/Q needs to be damped
            if 'dampRoverQ' in element:
                factor = float(element['dampRoverQ']['factor'])
                freq = self.getFrequency(element, 'dampRoverQ')
                self.damp_R_resonatorOrTWC(elID, freq, factor)
                self.damp_Q_resonatorOrTWC(elID, freq, factor)
            
            if 'dampR' in element:
                factor = float(element['dampR']['factor'])
                freq = self.getFrequency(element, 'dampR')
                self.damp_R_resonatorOrTWC(elID, freq, factor)
            
            if 'dampQ' in element:
                factor = float(element['dampQ']['factor'])
                freq = self.getFrequency(element, 'dampQ')
                self.damp_Q_resonatorOrTWC(elID, freq, factor)
            
            # check if fr needs to be shifted
            # needs to be last check, since others check for frequency
            if 'shift_fr' in element:
                delta_f = float(element['shift_fr']['deltaf'])
                freq = self.getFrequency(element, 'shift_fr')
                self.move_fr_resonatorOrTWC(elID, freq, delta_f)

        self.computeChecksum()

    
    def computeChecksum(self):
        """ Computes an md5 checksum of the impedance scenario
        
        Computes the check sum from the main file (this file),
        the scenario's yaml file, and all impedance source files. It ignores
        DocStrings, comments, and empty lines.
        
        Attributes
        ----------
        checksum : bytes
            The checksum as a bytes object
        checksumStr : str
            The checksum as a str object
        """
        
        hash_obj = hashlib.md5()

        # main file
        hashOfFile(hash_obj, self.baseFolder, 'impedance_scenario.py')

        # scenario file
        hashOfFile(hash_obj, self.scenarioFolder, self.scenarioFileName)
        
        # all impedance source files included in scenario
        fileNames = [imp_file['file'] for imp_file in self.table_impedance]
        
        for fileName in fileNames:
            hashOfFile(hash_obj, self.impedanceFolder, fileName)
        
        self.checksum = hash_obj.digest()
        self.checksumStr = hash_obj.hexdigest()
        
    
    def getFrequency(self, element, key_name):
        if 'freq' in element[key_name]:
            freq = float(element[key_name]['freq'])
        elif 'minFreq' in element[key_name]:
            freq = [float(element[key_name]['minFreq']),
                    float(element[key_name]['maxFreq'])]
        else:
            raise RuntimeError(f"Wrong format for frequency in {key_name} "
                               +"of element {element['file'}")
        return freq

class impedance2blond():

    """Class used to convert the impedance scenario to object usable by BLonD


    Attributes
    ----------
    table_impedance : list
        list of dictionaries generated by the scenario class containing all the impedance
    wakeList : list
        list containing the BLonD impedance sources to be solved in time
    impedanceList : list
            list containing the BLonD impedance sources to be solved in freq

    Examples
    --------
    >>> impedance_model = impedance2blond(my_scenario.table_impedance)
    >>> InducedVoltageFreq(Beam, Profile, impedance_model.impedanceList)
    >>> InducedVoltageTime(Beam, Profile, impedance_model.wakeList)
    """

    def __init__(self, table_impedance):
        
        self.table_impedance = table_impedance
        
        self.wakeAndImpListProcess()
    
    
    def generateResonator(self, fr, Rsh, Q):

        """
        Generates a BLonD Resonator based on the input data
                
        Parameters
        ----------
        fr : float,array
            array (or float) of resonant frequency.
        Rsh : float,array
            array (or float) of shunt impedance.
        Q : float,array
            array (or float) of quality factor Q.
        
        Returns
        -------
        Resonators : Resonators
            BLonD resonators
        """

        return Resonators(Rsh,fr,Q)

    def get_impedance(self, key, freq_array):
        imp = self.table_impedance[key]['impedance']
        imp.imped_calc(freq_array)
        return imp.impedance

    def generateInputTable(self, fr, ReZ, ImZ):

        """
        Generates a BLonD InputTable based on the input data
                
        Parameters
        ----------
        fr : float,array
            array (or float) of resonant frequency.
        ReZ : float,array
            array (or float) of the real part of the impedance.
        Q : float,array
            array (or float) of the imaginary part of the impedance.
        
        Returns
        -------
        InputTable : InputTable
            BLonD InputTable
        """

        return InputTable(fr, ReZ, ImZ)
        
    def generateTWC(self, fr, Rsh, alpha):

        """
        Generates a BLonD TravelingWaveCavity based on the input data
                
        Parameters
        ----------
        fr : float,array
            array (or float) of resonant frequency.
        Rsh : float,array
            array (or float) of shunt impedance.
        alpha : float,array
            array (or float) of time factor alpha.
        
        Returns
        -------
        TravelingWaveCavity : TravelingWaveCavity
            BLonD TravelingWaveCavity
        """

        return TravelingWaveCavity(Rsh, fr, alpha)

    def wakeAndImpListProcess(self):

        """
        Reprocess the wake and impedance list from the table_impedance
        """

        self.wakeList = list()  # all elements that have a calc_wake() function
        self.impedanceList = list()   # all elements that have a calc_impedance() function
        
        for imp in self.table_impedance:
            if imp['type'] == 'resonator':
                imp['impedance'] = self.generateResonator(imp['fr'], imp['Rsh'], imp['Q'])
                self.wakeList.append(imp['impedance'])
                self.impedanceList.append(imp['impedance'])
            elif imp['type'] == 'inputtable':
                imp['impedance'] = self.generateInputTable(imp['fr'], imp['ReZ'], imp['ImZ'])
                self.impedanceList.append(imp['impedance'])
            elif imp['type'] == 'twc':
                imp['impedance'] = self.generateTWC(imp['fr'], imp['Rsh'], imp['alpha'])
                self.wakeList.append(imp['impedance'])
                self.impedanceList.append(imp['impedance'])
            else:
                SystemExit('type of impedance not recognized when importing in BLonD')
