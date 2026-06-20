import h5py
import numpy as np
from matplotlib import pyplot as plt

class Velocity:
    def __init__(self, *data):
        self.x = data[0]
        self.y = data[1]
        self.z = data[2]
    
    @property
    def array(self):
        return np.array([self.x, self.y, self.z]).transpose()

class ImuData:
    def __init__(self, data):
        self._data = data

    @property
    def roll(self):
        return self._data[0]
    
    @property
    def pitch(self):
        return self._data[1]
    
    @property
    def yaw(self):
        return self._data[2]
    
    @property
    def x(self):
        return self._data[3]
    
    @property
    def y(self):
        return self._data[4]
    
    @property
    def z(self):
        return self._data[5]
    
    def __sub__(self, other):
        out = ImuData(self._data)
        for i in range(6):
            out._data[i] -= other._data[i]
        return out
    
    def __add__(self, other):
        out = ImuData(self._data)
        for i in range(6):
            out._data[i] += other._data[i]
        return out
    
    def __mul__(self, x):
        out = ImuData(self._data)
        for i in range(6):
            out._data[i] *= x
        return out
    
    def __truediv__(self, x):
        out = ImuData(self._data)
        for i in range(6):
            out._data[i] /= x
        return out
    
    def __floordiv__(self, x):
        out = ImuData(self._data)
        for i in range(6):
            out._data[i] //= x
        return out
    

class Data:
    def __init__(self, data, gt):
        side = "left"
        
        file = h5py.File(data, "r")
        data = {key: value for key, value in file.items()}

        # Timestamp data that everything is interpolated to
        self.ts = data["davis"][side]["image_raw_ts"]

        imu = data["davis"][side]["imu"]
        self.imu = []
        imu_ts = data["davis"][side]["imu_ts"]
        imu_interp = np.zeros((len(self.ts), 6))
        for i in range(6):
            imu_interp[:,i] = np.interp(self.ts, imu_ts, imu[:,i])
        for i in range(imu_interp.shape[0]):
            self.imu.append(ImuData(imu_interp[i]))

        self.video = data["davis"][side]["image_raw"]   

        file = h5py.File(gt, "r")
        data = {key: value for key, value in file.items()}

        depth = data["davis"][side]["depth_image_raw"]
        depth_ts = data["davis"][side]["depth_image_raw_ts"]
        self.depth =  np.zeros((len(self.ts), depth.shape[1], depth.shape[2]))
        for i in range(len(self.ts)):
            idx_nearest = abs(depth_ts - self.ts[i]).argmin()
            frame_nearest = depth[idx_nearest, ...]
            self.depth[i,...] = frame_nearest

        self.velocity = [Velocity(0,0,0)] * len(self.ts)
        for i in range(1, len(self.ts)):
            dt = self.ts[i] - self.ts[i-1]
            imu : ImuData = self.imu[i-1] + self.imu[i] * dt / 2
            R = self._rotation(imu)
            a = np.array([imu.x, imu.y, imu.z]).transpose()
            v = np.dot(R, self.velocity[i-1].array) + np.dot(R, a)
            self.velocity[i] = Velocity(v[0], v[1], v[2])

    def _rotation(self, imu : ImuData):
        R1 = np.array([
            [1, 0, 0],
            [0, np.cos(imu.roll), -np.sin(imu.roll)],
            [0, np.sin(imu.roll), np.cos(imu.roll)]
        ])
        R2 = np.array([
            [np.cos(imu.pitch), 0, np.sin(imu.pitch)],
            [0, 1, 0],
            [-np.sin(imu.pitch), 0, np.cos(imu.pitch)]
        ])
        R3 = np.array([
            [np.cos(imu.yaw), -np.sin(imu.yaw), 0],
            [np.sin(imu.yaw), np.cos(imu.yaw), 0],
            [0, 0, 1]
        ])
        return np.dot(R1, np.dot(R2, R3))

def play_video(*data):
    T = 10 / data[0].shape[0]
    N = len(data)

    if N <= 3:
        fig, axes = plt.subplots(1, N)
    else:
        n = int(np.ceil(np.sqrt(N)))
        fig, axes = plt.subplots(n, n)
        axes = axes.reshape((n*n))

    plt.ion()
    im = [None] * N
    for n in range(N):
        im[n] = axes[n].imshow(data[n][0,...])
        # plt.colorbar(im[n])
    for i in range(data[0].shape[0]):
        for n in range(N):
            im[n].set_data(data[n][i,...])
        plt.pause(T)
        plt.draw()


def play_flow(flow, T = None):
    if T is None:
        T = 10 / flow.shape[0]
    step = 3

    plt.ion()
    plot = plt.quiver(flow[0, ::step, ::step, 0], flow[0, ::step, ::step, 1])
    plt.show()
    for i in range(flow.shape[0]):
        plot.set_UVC(flow[i, ::step, ::step, 0], flow[i, ::step, ::step, 1])
        plt.pause(T)
        plt.draw()