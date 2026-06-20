import numpy as np

def depth_error(truth, est):
    """
    Calculates the error between an estimated depth map and
    a ground truth.

    Zero and nan values in either input are treated as missing
    data, and are excluded from the errors.

    :param ndarray truth: Ground truth depth map
    :param ndarray est: Estimated depth map

    :return: List of pixel-wise percent error values.
    :rtype: List[float]
    """
    idx = est != 0
    diff = abs((est[idx] - truth[idx]) / truth[idx])
    return [x for x in diff if not (np.isnan(x) or np.isinf(x))]
