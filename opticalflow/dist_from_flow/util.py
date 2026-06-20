import numpy as np


def derotation_matrix(roll, pitch, yaw):
    """
    Produces the rotation matrix needed to remove flow 
    components produced by rotational motion.

    All arguments are expected to be changes in angular
    orientation measurements, in radians.

    :param float roll: Change in roll (x rotation)
    :param float pitch: Change in pitch (y rotation)
    :param float yaw: Change in yaw (z rotation)
    """
    R1 = np.array([
        [1, 0, 0],
        [0, np.cos(roll), -np.sin(roll)],
        [0, np.sin(roll), np.cos(roll)]
    ])
    R2 = np.array([
        [np.cos(pitch), 0, np.sin(pitch)],
        [0, 1, 0],
        [-np.sin(pitch), 0, np.cos(pitch)]
    ])
    R3 = np.array([
        [np.cos(yaw), -np.sin(yaw), 0],
        [np.sin(yaw), np.cos(yaw), 0],
        [0, 0, 1]
    ])
    return np.matmul(R1, np.matmul(R2, R3))


def remove_outliers(data, k=3):
    """
    Remove data that lies outside a normal distribution.

    Any data that is beyond the specified factor of sigma from the mean
    is set to the limit that it exceeded.

    :param ndarray data: Data to filter

    :param k: Factor of standard deviation to limit data to, default 3.
    :type k: float, optional

    :return: Data with outliers capped, same shape as im
    :rtype: ndarray
    """
    m = np.mean(data)
    s = np.std(data)
    out = data.copy()

    out[data > (m + (k*s))] = (m + (k*s))
    out[data < (m - (k*s))] = (m - (k*s))

    return out


def unflatten(flat, shape):
    """
    Helper for reshaping flattened image vector data.

    :param ndarray flat: 3xK array of vector values.
    :param tuple shape: Output shape, (N, M). N * M must be equal to K.

    :return: NxMx3 array of vectors.
    :rtype: ndarray
    """
    return np.stack([
        flat[0,:].reshape(shape),
        flat[1,:].reshape(shape),
        flat[2,:].reshape(shape),
    ],
    axis=2
    )

