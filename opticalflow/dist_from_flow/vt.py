"""
This module contains functions that attempt to estimate a depth image
based on the cameras combined tangential (y-z plane, in the body frame) motion.
"""

import cv2
import numpy as np
from .util import *


def dist_from_flow_fb(im, im_prev, d_t, d_roll, d_pitch, d_yaw, vx, vy, fov, f, filter_dir):
    """
    Estimate a depth map from an image using Farneback optical flow.

    :param ndarray im: Current grayscale image
    :param ndarray im: Previous grayscale image
    :param float dt: Change in timestamp between frames
    :param float d_roll: Change in roll measurement between frames
    :param float d_pitch: Change in pitch measurement between frames
    :param float d_yaw Change in yaw measurement between frames
    :param float vx: Average velocity between frames in the cameras x (right) direction
    :param float vy: Average velocity between frames in the cameras y (up) direction
    :param float fov: Camera field-of-view, in radians
    :param float f: Focal length of camera in pixels
    :param bool filter_dir: Remove flow that is not in the correct direction
    
    :return: Optical flow and depth estimates
    :rtpye: Tuple[ndarray, ndarray]
    """
    flow = cv2.calcOpticalFlowFarneback(im_prev, im, None, 0.5, 3, 15, 3, 5, 1.2, 0)

    rot = derotation_matrix(d_roll, d_pitch, d_yaw)

    x_old = np.ndarray(im.shape)
    y_old = np.ndarray(im.shape)

    for i in range(im.shape[0]):
        for j in range(im.shape[1]):
            x_old[i,j] = j - (im.shape[1]//2)
            y_old[i,j] = (im.shape[0]//2) - i

    v = np.sqrt(vx**2 + vx**2) + 1e-9
    if filter_dir:
        # Remove flow components that are not pointing away from center
        unit = np.stack([np.ones(im.shape) * -(vx / v), np.ones(im.shape) * -(vy / v)], axis=2) # Unit vectors in opposite direction of velocity
        s = np.multiply(unit, flow).sum(axis = 2) # Scale of flow in direction opposite velocity
        flow = np.multiply(unit, np.stack([s, s], axis = 2)) # Replace flow with only outward component

    x_new = x_old + flow[:,:,0]
    y_new = y_old - flow[:,:,1]

    # Calculate rays to previous and current position of each "matched" pixel
    r1 = np.stack([x_old, y_old, np.ones(im.shape)*f], axis=2)
    r2 = np.stack([x_new.reshape(-1), 
                   y_new.reshape(-1), 
                   np.ones(im.size)*f], 
                axis=0)
    # Remove flow due to rotation of the camera from the new position
    r2p = unflatten(np.matmul(rot.transpose(), r2), im.shape)
    # Calculate flow of this point in radians/s
    c = np.multiply(r1, r2p).sum(axis=2) / (np.multiply(np.linalg.norm(r1, axis=2), np.linalg.norm(r2p, axis=2)))
    f_out = np.arccos(c) / d_t
    
    # Calculate angle from center straight line
    center = np.stack([np.zeros(im.shape), np.zeros(im.shape), np.ones(im.shape)*f], axis=2)
    c_gamma = np.multiply(center, r1).sum(axis=2) / (f * np.linalg.norm(r1, axis=2))
    gamma = np.arccos(c_gamma)

    # Estimate distance
    d_out = np.divide(v, np.cos(gamma) * f_out)

    return (f_out, d_out)