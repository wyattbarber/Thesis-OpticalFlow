import h5py
import numpy as np
import glob
from matplotlib import pyplot as plt
from skimage.transform import resize
from typing import Tuple
import os

class Data:
    def __init__(self, dataset: str, subset: str, trajectory: str, root: str = None, shape = None):
        if root is None:
            root = ""
        if shape is None:
            shape = (256, 256)

        self._set = dataset
        self._subset = subset
        self._trajectory = trajectory

        fnames = glob.glob(f"{root}{dataset}/{subset}/color_left/{trajectory}/frames/*")
        self._video = np.ndarray((len(fnames), *shape), dtype=np.uint8)
        for i in range(len(fnames)):
            im = np.mean(plt.imread(fnames[i]), axis=2)
            self._video[i,...] = resize(im, shape, anti_aliasing=True).astype(np.uint8)
            print(f"Loading images, {round(i * 100 / len(fnames))}% done.", end='\r')

        fnames = glob.glob(f"{root}{dataset}/{subset}/depth/{trajectory}/frames/*")
        self._depth = np.ndarray((len(fnames), *shape))
        for i in range(len(fnames)):
            im = plt.imread(fnames[i])
            self._depth[i,...] = resize(im, shape, anti_aliasing=True) * 1000 # Convert to mm
            print(f"Loading depth maps, {round(i * 100 / len(fnames))}% done.", end='\r')

        file = h5py.File(f"{root}{dataset}/{subset}/sensor_records/sensor_records.hdf5", "r")
        data = {key: value for key, value in file.items()}

        self._v = self._interp(data[trajectory]["groundtruth"]["velocity"])
        self._att = self._interp(data[trajectory]["groundtruth"]["attitude"])
        self._w = self._interp( data[trajectory]["groundtruth"]["angular_velocity"])   
        self._a = self._interp( data[trajectory]["imu"]["accelerometer"])   
        self._g = self._interp( data[trajectory]["imu"]["gyroscope"])          
        
    def _interp(self, data):
        out = np.ndarray((self._video.shape[0], data.shape[1]))
        for i in range(data.shape[1]):
            f = np.interp(
                    self.ts, 
                    [x / 100 for x in range(data.shape[0])],
                    data[:,i]
                )
            out[:,i] = f
        return out

    @property
    def velocity(self):
        return self._v
    
    @property
    def angular_velocity(self):
        return self._w
    
    @property
    def attitude(self):
        return self._att
    
    @property
    def video(self):
        return self._video
    
    @property
    def depth(self):
        return self._depth

    @property 
    def ts(self):
        return [x / 25 for x in range(self._video.shape[0])]
    
    @property
    def accel(self):
        return self._a
    
    @property
    def gyro(self):
        return self._g
    
    @property
    def id(self):
        return f"{self._set}_{self._subset}_{self._trajectory}"
    

def reformat(dataset: str, subset: str, trajectory: str, root: str, shape: Tuple[int,int], dst: str):
    data = Data(dataset, subset, trajectory, root, shape)

    with h5py.File(f"{dst}/{data.id}.h5", "w") as newdata:
        newdata.create_dataset("video", data=data.video, dtype=np.uint8)
        newdata.create_dataset("depth", data=data.depth)
        newdata.create_dataset("velocity", data=data.velocity)
        newdata.create_dataset("attitude", data=data.attitude)
        newdata.create_dataset("angular_velocity", data=data.angular_velocity)
        newdata.create_dataset("accelerometer", data=data.accel)
        newdata.create_dataset("gyroscope", data=data.gyro)
        newdata.create_dataset("timestamps", data=data.ts)


def reformat_set(root: str, dataset: str, shape: Tuple[int,int], dst: str):
    for path1 in glob.glob(f"{root}/{dataset}/*"):
        subset = os.path.basename(path1)
        for path2 in glob.glob(f"{root}/{dataset}/{subset}/depth/*"):
            trajectory = os.path.basename(path2)
            reformat(dataset, subset, trajectory, root, shape, dst)


def reformat_all(root: str, dst: str, shape: Tuple[int,int]):
    reformat_set(root, "Kite_training", shape, dst)
    reformat_set(root, "PLE_training", shape, dst)


if __name__ == "__main__":
    reformat_all(
        "opticalflow/testdata/MidAir/",
        "opticalflow/testdata/MidAir/preprocessed",
        (256, 256)
    )