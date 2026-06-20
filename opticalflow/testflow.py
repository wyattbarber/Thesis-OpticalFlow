from matplotlib import pyplot as plt
import cv2
import numpy as np
from testdata.MidAir import iter_data
from util import play_video
from pickle import dump
from dist_from_flow import vx, vt, dist_from_flow_fb
from analyze import depth_error
from fill import fill_interp, fill_plane_fit
from concurrent.futures import ProcessPoolExecutor

F = 128 # Focal length of lens in pixels. (image size / 2 per MidAir dataset specs)
FOV = np.deg2rad(90) # Camera field of view, in radians

for _data in iter_data():
    data = _data.crop(0.5)

    f = np.zeros((data.video.shape[0]-1, data.video.shape[1], data.video.shape[2]))
    cf = np.zeros((data.video.shape[0]-1, data.video.shape[1], data.video.shape[2]))
    d = np.zeros((data.video.shape[0]-1, data.video.shape[1], data.video.shape[2]))
    d_interp = np.zeros((data.video.shape[0]-1, data.video.shape[1], data.video.shape[2]))
    d_planes = np.zeros((data.video.shape[0]-1, data.video.shape[1], data.video.shape[2]))
    dt = data.ts[1] - data.ts[0] # update rate is constant

    for i in range(data.video.shape[0]-1):
        avg_w = (data.angular_velocity[i+1,:] + data.angular_velocity[i,:]) / 2
        avg_v = (data.velocity[i+1,:] + data.velocity[i,:]) / 2
        # avg_w = data.angular_velocity[i,:]
        # avg_v = data.velocity[i,:]

        _c, _f, _d = dist_from_flow_fb(
            data.video[i+1,...], data.video[i,...],
            dt,
            avg_w[1] * dt, -avg_w[2] * dt, -avg_w[0] * dt,
            avg_v[1], -avg_v[2], -avg_v[0],
            F
        )

        cf[i,...] = _c
        f[i,...] = _f
        d[i,...] = _d

        print(f"Proccessing {data.id}, {round(i * 100 / data.video.shape[0])}% done.", end='\r')


    d_filtered = d.copy()
    d_filtered[d > 500] = np.nan
    N = min(data.video.shape[0], data.depth.shape[0], d_filtered.shape[0])
    play_video(data.video[:N,...], data.depth[:N,...], f, cf, d_filtered, T = 1/25)
    plt.close()

    with open(f"{data.id}.pickle", "wb") as file:
        dump({
            "id": data.id,
            "flow": f,
            "cos_flow": cf,
            "depth_est": d,
        }, file)