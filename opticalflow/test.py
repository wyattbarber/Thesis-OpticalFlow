from matplotlib import pyplot as plt
import cv2
import numpy as np
from testdata.MyData import iter_data
from util import play_video

data = next(iter_data())


play_video(data.video, data.depth, T = 1/30)