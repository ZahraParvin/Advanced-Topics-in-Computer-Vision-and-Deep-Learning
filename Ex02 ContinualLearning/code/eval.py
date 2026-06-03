import imageio.v2 as imageio
import numpy as np
from prettytable import PrettyTable

from solution import taskwise_miou

from labels import NAMES
from samples import SAMPLE_NAMES


def intersection_and_union(pred, gt):
    is_and_us = np.zeros((20, 2))
    ids = np.unique(gt)
    for id in ids:
        intersection = np.sum(np.logical_and(pred==id, gt==id))
        union = np.sum(np.logical_or(pred==id, gt==id))
        is_and_us[id, :] = intersection, union
    return is_and_us


def main():
    setting = (14, 5) # 14-5 setting
    n_tasks = 1 + (19-setting[0]) // setting [1] # 2 tasks
    # init result matrix
    res = -np.ones((n_tasks, n_tasks))
    table = PrettyTable()
    table.add_column("Class", NAMES)
    tasktable = PrettyTable(["After...", "mIoU Task 0", "mIoU Task 1"])
    for t in range(n_tasks):
        # init metrics
        intersections_unions = np.zeros((20,2), dtype=float)
        for img_name in SAMPLE_NAMES:
            # load prediction and ground truth
            pred = imageio.imread(f"./data/eval/FT_14-5_T{t}/{img_name}_leftImg8bit.png")
            gt = imageio.imread(f"./data/eval/FT_14-5_T{t}/gt_{img_name}_task{t}_testing.png")
            intersections_unions += intersection_and_union(pred, gt)
        ious = intersections_unions[:, 0] / intersections_unions[:, 1]
        table.add_column(f"Task {t}", np.where(np.isnan(intersections_unions[:,1]), "--", np.round(ious*100, 2)))
        for t_prev in range(t+1):
            res[t_prev, t] = taskwise_miou(ious, setting=setting, task=t_prev)
        tasktable.add_row([f"Task {t}"] + [np.round(v*100, 2) if v > 0 else '--' for v in res[:,t]])
    print(table)
    print(tasktable)
    np.save("results.npy", res)
    return


if __name__ == '__main__':
    main()