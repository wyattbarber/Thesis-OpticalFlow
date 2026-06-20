import h5py
import numpy as np
from matplotlib import pyplot as plt


def play_video(*data, T = None, rescale = False):
    if T is None:
        T = 10 / data[0].shape[0] 
    N = len(data)

    if N == 1:        
        fig, a = plt.subplots(1, N)
        axes = [a]
    elif N <= 3:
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
            d = data[n][i,...]
            if rescale:
                m = np.min(d)
                r = np.max(d) - m
                d -= m
                d /= r
            im[n].set_data(d)
        plt.pause(T)
        plt.draw()


def play_flow(flow, T = None):
    if T is None:
        T = 10 / flow.shape[0]
    step = 3

    plt.ion()
    plot = plt.quiver(flow[0, ::step, ::step, 0], -flow[0, ::step, ::step, 1])
    plt.show()
    for i in range(flow.shape[0]):
        plot.set_UVC(flow[i, ::step, ::step, 0], -flow[i, ::step, ::step, 1])
        plt.pause(T)
        plt.draw()