import h5py
import numpy as np
from scipy.spatial.transform import Rotation
import glob
import os
from copy import deepcopy

class Data:
    def __init__(self, file: str):
        fname = os.path.basename(file)
        id, _ = os.path.splitext(fname)
        self._id = id
        self._crop = -1
        
        with h5py.File(file, "r") as data:
            self._video = data["video"][()]
            self._depth = data["depth"][()]
            self._att = data["attitude"][()]
            self._v0 = data["velocity"][()]
            self._w = data["angular_velocity"][()]
            self._a = data["accelerometer"][()]
            self._g = data["gyroscope"][()]
            self._ts = data["timestamps"][()]

        self._v1 = np.zeros(self._v0.shape)
        for i in range(self._v0.shape[0]):
            r = Rotation.from_quat(self._reorder_quat(self._att[i,])).as_matrix()
            self._v1[i,:] = np.matmul(r.transpose(), self._v0[i,:])

    def _reorder_quat(self, q):
        """
        Changes quaternion from wxyz to xyzw
        """
        return [q[1], q[2], q[3], q[0]]

    def crop(self, c: float):
        """
        Returns a cropped deep copy of the data

        Cropping is done as a percentage of the original length, always starting at index 0.

        :param float c: Amount of the original data to keep, in %.

        :return: Cropped data copy
        :rtype: Data
        """
        out = deepcopy(self)
        out._crop = int(c * len(self))
        return out

    def __len__(self):
        """
        :return: Number of samples recorded in this dataset.
        :rtype: int
        """
        return self.ts.shape[0]
    
    @property
    def video(self):
        return self._video[:self._crop,...]
    
    @property
    def depth(self):
        return self._depth[:self._crop,...]
    
    @property
    def velocity(self):
        return self._v1[:self._crop,...]
    
    @property
    def angular_velocity(self):
        return self._w[:self._crop,...]
    
    @property
    def accel(self):
        return self._a[:self._crop,...]
    
    @property
    def gyro(self):
        return self._g[:self._crop,...]   
    
    @property
    def ts(self):
        return self._ts[:self._crop,...]
    
    @property
    def id(self):
        return self._id
    

def iter_data():
    root = os.path.dirname(__file__)
    for file in glob.glob(f"{root}/preprocessed/*.h5"):
        yield Data(file)