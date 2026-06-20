from matplotlib import pyplot as plt
import cv2
import numpy as np
from testdata.MidAir import iter_data
from util import play_video
from skimage.filters import sobel_h, sobel_v



for data in iter_data():
    shape = (data.video.shape[0]-1, data.video.shape[1], data.video.shape[2])
    flow = np.zeros(shape)
    dx = np.zeros(shape)
    dy = np.zeros(shape)
    div = np.zeros(shape)
    s = np.zeros(shape)

    for i in range(data.video.shape[0]-1):
        f = cv2.calcOpticalFlowFarneback(data.video[i,...], data.video[i+1,...], flow[i-1,...] if i>0 else None, 0.5, 3, 15, 3, 5, 1.2, 0)

        flow[i,...] = np.linalg.norm(f, axis = 2)
        dx[i,...] = sobel_v(f[:,:,0])
        dy[i,...] = sobel_h(f[:,:,1])
        div[i,...] = dx[i,...] + dy[i,...]
        s[i,...] = np.divide(data.depth[i,...], div[i,...])

        print(f"Proccessing {data.id}, {round(i * 100 / data.video.shape[0])}% done.", end='\r')

    play_video(data.video[:-1,...], flow, dx, dy, div, data.depth[:-1,...], s, T = 1/25)

