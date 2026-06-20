import numpy as np
from scipy.interpolate import griddata
from concurrent.futures import ProcessPoolExecutor, Executor


def neighbors(coords, pt, N):
    """
    Finds the nearest valid pixels to a given point.

    Uses the coords input to determine the "valid" pixels,
    these may be filtered to include only non-zero points, 
    remove nan, etc.

    :param Tuple[ndarray] coords: Indices of valid pixels
    :param Tuple[int, int] pt: Pixel coordinates of the point to search from
    :param int N: Number of neighbors to return

    :return: Nx2 array of indices of valid neighbor pixel coordinates.
    :rtpye: ndarray
    """
    # Reformat coordinates from rows, cols to (pt0, pt1, ...)
    c = [(coords[0][i], coords[1][i]) for i in range(len(coords[0]))]
    dist = [np.linalg.norm(c[i] - pt) for i in range(len(c))]
    idx = np.argsort(dist)
    return tuple(c[i] for i in idx[:N])


def depth_to_xyz(px, depth, f):
    """
    Converts pixel coordinates and a depth value to
    x,y,z coordinates.

    Coordinates are returned in the camera frame
    (origin at the center of the image).

    :param Tuple[int, int] px: Pixel coordinates of depth value
    :param float depth: Depth value at px, in mm
    :param int f: Camera focal length, in pixels
    
    :return: x,y,z coordinates of the point in mm
    :rtype: Tuple[float, float, float]
    """
    r = np.array([*px, f])
    l = depth / np.linalg.norm(r)
    return l * r


def trace_ray(pt, f, p, n):
    """
    Calculate the distance to a plane at a given pixel coordinate.

    The pixel coordinates given should be in camera coordinates,
    with the origin at the center of the image.

    The vectors describing the plane should also be given in the coordinates
    of the camera. The plane values should be in mm.

    :param Tuple[int, int] pt: Pixel coordinate to trace from.
    :param int f: Focal length of camera in pixels.
    :param Tuple[float, float, float] p: Coordinates of plane centroid.
    :param Tuple[float, float, float] n: Normal vector to the plane.

    :return: Distance to plane in mm.
    :rtype: float
    """
    r = np.array([*pt, f])
    l = np.dot(p, n) / np.dot(r, n)
    return np.linalg.norm(l * r)


def fit_plane(*pts):
    """
    Fits a plane to a set of points in space.

    :param ndarray pts: Each value is an array of x,y,z coordinates

    :return: A point on the plane and the planes normal vector.
    :rtype: Tuple[ndarray, ndarray]
    """
    centroid = np.mean(np.stack(pts, axis=1), axis=1)
    d = (pts - centroid)
    u, s, v = np.linalg.svd(d)
    return (centroid, v[2,:])


def bbox(*pts):
    """
    Determine bounding box coordinates for a set of points.

    :param ndarray pts: Each value is an array of coordinates

    :return: 2xN array of min,max values for each dimension of the input points
    :rtype: ndarray
    """
    out = np.ndarray((2, len(pts[0])))
    for i in range(len(pts[0])):
        out[0,i] = min(pt[i] for pt in pts)
        out[1,i] = max(pt[i] for pt in pts)
    return out.astype(int)


def plane(depth, N, pts, f):
    """
    Helper to fill an image with depth estimations 
    for a single fitted plane.

    Produces a function for a given set of constant parameters,
    which only takes the pixel coordinates to fit a plane to.
    This is to simplify mapping the function to an executor.

    The generated function produces an image as output, which is
    filled with 0 except for the region filled with a plane fit around the
    specified point.

    :param ndarray depth: Depth image to fill
    :param int N: Number of neighbors to use when fitting a plane
    :param Tuple[ndarray] pts: Valid non-zero point coordinates for plane fitting
    :param int f: Camera focal length in pixels

    :return: Function that produces partial depth map.
    :rtype: Callable[ndarray, [Tuple[int,int]]]
    """
    def _inner(pt):
        out = np.zeros(depth.shape)
        s = neighbors(pts, pt, N)
        p, n = fit_plane(
            *[
                depth_to_xyz((x[0] - (depth.shape[0]//2), x[1] - (depth.shape[1]//2)), depth[x[0], x[1]], f)
                  for x in s],
            )
        b = bbox(*s)
        for i in range(b[0,0], b[1,0]+1):
            for j in range(b[0,1], b[1,1]+1):
                out[i,j] = trace_ray((i,j), f, p, n)
        return out

    return _inner


def fill_plane_fit(depth, f, density, min_planes, N):
    """
    Fills sparse depth estimation by fitting a large number 
    of rectangular planes to randomly selected points.

    :param ndarray depth: Image to fill
    :param int f: Focal length in pixels
    :param float density: Percentage of non-zero points to fit planes for
    :param int min_planes: Minimum number of planes, if non-zero points are few
    :param int N: Number of neighbors to use to fit each plane
    """
    s = np.where((depth != 0) & np.isfinite(depth))
    n = int(density * len(s))
    if n < min_planes:
        n = min_planes
    if n > len(s):
        n = len(s)
    idx = np.random.choice(len(s), n, replace=False)

    planes = [plane(depth, N, s, f)(x) for x in idx]
    stacked = np.stack(planes, axis=2)
    return np.max(stacked, axis=2)


def fill_interp(depth):
    """
    Fills a sparse depth estimation using scipys griddata
    function:

    :param ndarray depth: Input depth estimates.

    :return: Interpolated depth estimates.
    :rtype: ndarray
    """
    points = np.nonzero(depth)
    values = depth[depth != 0]
    zero_points = np.where(depth == 0)

    interp = griddata(points, values, zero_points)

    out = depth.copy()
    out[out == 0] = interp

    return out