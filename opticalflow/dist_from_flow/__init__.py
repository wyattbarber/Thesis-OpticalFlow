import cv2
import numpy as np
from .util import *

def dist_from_flow_fb(im, im_prev, d_t, d_roll, d_pitch, d_yaw, vx, vy, vz, f):
    """
    Estimate a depth map from an image using Farneback optical flow.

    Attempts to estimate depth based on combined normal (body frame x axis) and tangential
    (body frame y-z plane) motion.

    :param ndarray im: Current grayscale image
    :param ndarray im: Previous grayscale image
    :param float d_t: Change in timestamp between frames
    :param float d_roll: Change in roll measurement between frames, in the camera x (right) axis
    :param float d_pitch: Change in pitch measurement between frames, in the camera y (up) axis
    :param float d_yaw Change in yaw measurement between frames, in the camera z (forward) axis
    :param float vx: Average velocity between frames in the camera x (right) axis
    :param float vy: Average velocity between frames in the camera y (up) axis
    :param float vz: Average velocity between frames in the camera z (forward) axis
    :param float f: Focal length of camera in pixels
    
    :return: Optical flow and depth estimates
    :rtpye: Tuple[ndarray, ndarray]
    """
    flow = cv2.calcOpticalFlowFarneback(im_prev, im, None, 0.5, 3, 30, 3, 5, 1.2, 0)

    rot = derotation_matrix(d_roll, d_pitch, d_yaw)

    x_old = np.ndarray(im.shape)
    y_old = np.ndarray(im.shape)

    for i in range(im.shape[0]):
        for j in range(im.shape[1]):
            x_old[i,j] = j - (im.shape[1]/2)
            y_old[i,j] = (im.shape[0]/2) - i

    x_new = x_old + flow[:,:,1]
    y_new = y_old - flow[:,:,0]
    
    # Calculate rays to previous and current position of each "matched" pixel
    r1 = np.stack([x_old, y_old, np.ones(im.shape)*-f], axis=2)
    r2 = np.stack([x_new.reshape(-1), 
                   y_new.reshape(-1), 
                   np.ones(im.size)*-f], 
                axis=0)
    # Remove flow due to rotation of the camera from the new position
    r2p = unflatten(np.matmul(rot, r2), im.shape)

    # Distance traveled in this timestep
    d = np.ones(im.shape) * np.sqrt(vx**2 + vy**2 + vz**2) * d_t

    # Estimate distance
    a = np.multiply(r1, r2p).sum(axis=2)
    b = np.multiply(np.linalg.norm(r1, axis=2), np.linalg.norm(r2p, axis=2))
    cos_flow = np.divide(a, b)
    cos_flow_smooth = cv2.blur(cos_flow, (5,5))
    x = ((np.ones(im.shape) - cos_flow_smooth) * 2) + 1e-9

    dist = np.sqrt(np.divide(np.square(d), x))

    return (cos_flow_smooth, np.arccos(cos_flow_smooth)/d_t, dist)


def weighted_smooth(data: np.ndarray, im: np.ndarray, k: int):
    """
    Smooths an image with a weighted average.
    Weights of the average are determined by the similarity of the intensity 
    of neighboring pixels.

    :param ndarray data: Image to smooth.
    :param ndarray im: Image to use for determining similarity based weights. Same shape as data.
    :param int k: Size of the averaging window.
    """
    I = im.shape[0]
    J = im.shape[1]

    out = data.copy()

    for i in range(k//2, I - k//2):
        for j in range(k//2, J - k//2):
            window = data[i:i+k, j:j+k]

            mask = im[i:i+k, j:j+k].copy().astype(np.float32)
            mask -= im[k//2,k//2]
            mask = np.square(mask) 
            mask /= np.sum(mask)

            out[i,j] = np.multiply(window, mask).sum()

    return out