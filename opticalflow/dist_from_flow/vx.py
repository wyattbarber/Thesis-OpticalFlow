"""
This module contains functions that attempt to estimate a depth image
based on the cameras forward (x axis, in the body frame) motion.
"""

import numpy as np
from .util import *
import cv2


def dist_from_flow_lk(im, im_prev, d_t, d_roll, d_pitch, d_yaw, v, fov, f):
    """
    Estimate a depth map from an image using pyramidal Lukas-Kanade optical flow.

    :param ndarray im: Current grayscale image
    :param ndarray im: Previous grayscale image
    :param float dt: Change in timestamp between frames
    :param float d_roll: Change in roll measurement between frames
    :param float d_pitch: Change in pitch measurement between frames
    :param float d_yaw Change in yaw measurement between frames
    :param float v: Average forward (x axis) velocity between frames
    :param float fov: Camera field-of-view, in radians
    :param float f: Focal length of camera in pixels
    
    :return: Optical flow and depth estimates
    :rtpye: Tuple[ndarray, ndarray]
    """
    f_out = np.zeros(im.shape)
    d_out = np.zeros(im.shape)

    pts = cv2.goodFeaturesToTrack(im_prev, mask=None,
                                    maxCorners = 10000, 
                                    qualityLevel = 0.1, 
                                    minDistance = 3, 
                                    blockSize = 20)
    pts2, st, err = cv2.calcOpticalFlowPyrLK(im_prev, im,
                                    pts, None,
                                    winSize = (15, 15), 
                                    maxLevel = 2, 
                                    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 
                                        10, 0.03)
                                    )
    
    rot = derotation_matrix(d_roll, d_pitch, d_yaw)    
                                
    good_old = pts[st == 1] 
    good_new = pts2[st == 1] 
  
    for j, (new, old) in enumerate(zip(good_new,  
                                       good_old)): 
        a, b = old.ravel()
        x_old = a - (im.shape[1]//2)
        y_old = (im.shape[0]//2) - b

        c, d = new.ravel()
        x_new = c - (im.shape[1]//2)
        y_new = (im.shape[0]//2) - d

        # Calculate rays to previous and current position
        r1 = np.array([x_old, y_old, f])
        r2 = np.array([x_new, y_new, f])
        # Remove flow due to rotation of the camera from the new position
        r2p = np.matmul(rot.transpose(), r2.transpose())
        c = np.dot(r1, r2p) / (np.linalg.norm(r1) * np.linalg.norm(r2p))
        # Calculate flow of this point in radians/s
        flow = np.arccos(c) / d_t

        # Calculate angle from center straight line
        c_gamma = np.dot(r1, np.array([0, 0, f])) / (f * np.linalg.norm(r1))
        gamma = np.arccos(c_gamma)

        # Estimate distance
        f_out[int(b), int(a)] = flow
        d_out[int(b), int(a)] = abs(v * np.sin(gamma) / flow)

    return (f_out, d_out)


def dist_from_flow_fb(im, im_prev, d_t, d_roll, d_pitch, d_yaw, v, fov, f, filter_dir):
    """
    Estimate a depth map from an image using Farneback optical flow.

    :param ndarray im: Current grayscale image
    :param ndarray im: Previous grayscale image
    :param float dt: Change in timestamp between frames
    :param float d_roll: Change in roll measurement between frames
    :param float d_pitch: Change in pitch measurement between frames
    :param float d_yaw Change in yaw measurement between frames
    :param float v: Average forward (x axis) velocity between frames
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

    if filter_dir:
        # Remove flow components that are not pointing away from center
        pos = np.stack([x_old, y_old], axis=2)
        a = np.linalg.norm(pos, axis = 2) + 1e-9
        unit = np.divide(pos, np.stack([a, a], axis = 2)) # Unit vectors pointing out
        s = np.multiply(unit, flow).sum(axis = 2) # Scale of flow in outward direction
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

    # if filter_dir:
    #     flow_derotate = r2p[:,:,:2] - r1[:,:,:2]
    #     flow_derotate[:,:,1] *= -1
    #     # Remove flow components that are not pointing away from center
    #     pos = np.stack([x_old, y_old], axis=2)
    #     a = np.linalg.norm(pos, axis = 2) + 1e-9
    #     unit = np.divide(pos, np.stack([a, a], axis = 2)) # Unit vectors pointing out
    #     s = np.multiply(unit, flow_derotate).sum(axis = 2) # Scale of flow in outward direction
    #     _f = np.multiply(unit, np.stack([s, s], axis = 2)) # Replace flow with only outward component
    #     r2p_2 = r1 + np.stack([_f[:,:,0], _f[:,:,1] * -1, np.ones(im.shape)*f], axis = 2)

    # Calculate flow of this point in radians/s
    c = np.multiply(r1, r2p).sum(axis=2) / (np.multiply(np.linalg.norm(r1, axis=2), np.linalg.norm(r2p, axis=2)))
    f_out = np.arccos(c) / d_t
    
    # Calculate angle from center straight line
    center = np.stack([np.zeros(im.shape), np.zeros(im.shape), np.ones(im.shape)*f], axis=2)
    c_gamma = np.multiply(center, r1).sum(axis=2) / (f * np.linalg.norm(r1, axis=2))
    gamma = np.arccos(c_gamma)

    # Estimate distance
    d_out = np.divide(v * np.sin(gamma), f_out)

    return (f_out, d_out)