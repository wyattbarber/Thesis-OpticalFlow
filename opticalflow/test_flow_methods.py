from matplotlib import pyplot as plt
import cv2
import numpy as np
from testdata.MyData import iter_data
from util import play_video

def main():
    for data in iter_data():
        print(f"Processing {data.id} Farneback flow")
        flow_fb = [cv2.calcOpticalFlowFarneback(data.video[i,...], data.video[i+1,...], None, 0.5, 3, 15, 3, 5, 1.2, 0) for i in range(data.video.shape[0]-1)]
        
        print(f"Processing {data.id} Lukas-Kanade flow")
        flow_lk = [np.zeros((*data.video.shape[1:], 2))] * (data.video.shape[0]-1)
        for i in range(data.video.shape[0]-1):
            pts = cv2.goodFeaturesToTrack(data.video[i,...], mask=None,
                                            maxCorners = 10000, 
                                            qualityLevel = 0.1, 
                                            minDistance = 3, 
                                            blockSize = 20)
            pts2, st, err = cv2.calcOpticalFlowPyrLK(data.video[i,...], data.video[i+1,...],
                                            pts, None,
                                            winSize = (15, 15), 
                                            maxLevel = 3, 
                                            criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 
                                                10, 0.03)
                                            )
                                        
            good_old = pts[st == 1] 
            good_new = pts2[st == 1] 
        
            for j, (new, old) in enumerate(zip(good_new, good_old)): 
                a, b = old.ravel()
                x_old = a - (flow_lk[i].shape[1]//2)
                y_old = (flow_lk[i].shape[0]//2) - b
                # x_old = a
                # y_old = b

                c, d = new.ravel()
                x_new = c - (flow_lk[i].shape[1]//2)
                y_new = (flow_lk[i].shape[0]//2) - d
                # x_new = c
                # y_new = d

                flow_lk[i][int(b), int(a), :] = np.array([x_new, y_new]) - np.array([x_old, y_old])

            flow_fb[i][flow_lk[i] == 0] = np.nan
        
        print(f"Processing {data.id} error stats")
        # diff = np.linalg.norm(np.stack([flow_fb[i] - flow_lk[i] for i in range(len(flow_fb))], axis=2), axis=2).flatten()
        diff = np.stack([flow_fb[i][:,:,0] - flow_lk[i][:,:,0] for i in range(len(flow_fb))], axis=2).flatten()

        print(f"Error: min {np.nanmin(diff)}, max {np.nanmax(diff)}, mean {np.nanmean(diff)}")

if __name__ == "__main__":
    main()