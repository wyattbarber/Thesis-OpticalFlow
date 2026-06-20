from abc import ABC, abstractmethod


class Data(ABC):
    """
    Common interface for test data from various datasets.

    Contains data for one single recording/trajectory.
    """

    @property
    @abstractmethod
    def velocity(self):
        """
        Provides ground truth velocity measurements,
        in drone body coordinates (x is forward facing, 
        z points downwards, and y is to the right).

        :return: 2-D array of (x, y, z) velocity samples.
        :rtype: ndarray
        """
        pass

    @property
    @abstractmethod
    def video(self):
        """
        Provides a numpy array containing all grayscale
        video frames.

        :return: 3-D array of video frames
        :rtype: ndarray
        """
        pass

    @property
    @abstractmethod
    def depth(self):
        """
        Provides a numpy array containing all ground truth
        depth measurements.

        :return: 3-D array of video frames
        :rtype: ndarray
        """
        pass