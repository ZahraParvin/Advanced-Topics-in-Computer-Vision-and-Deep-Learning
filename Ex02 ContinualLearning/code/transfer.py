import imageio.v2 as imageio

from visualization import colored_gt
from solution import transfer_labels

from samples import SAMPLE_NAMES


def main():
    setting = (14, 5) # 14-5 setting
    n_tasks = 1 + (19-setting[0]) // setting [1] # 2 tasks
    for t in range(n_tasks):
        if t == 0:
            print(f"Initial task -- Using ground truth only.")
        else:
            print(f"Augmenting GT of task {t} with predictions from task {t-1}...")
            for img_name in SAMPLE_NAMES:
                pred = imageio.imread(f"./data/eval/FT_14-5_T{t-1}/{img_name}_leftImg8bit.png")
                gt = imageio.imread(f"./data/eval/FT_14-5_T{t}/gt_{img_name}_task{t}_training.png")
                combined = transfer_labels(pred, gt)
                imageio.imwrite(f"./data/transfer/pseudo_gt_{img_name}_task{t}_training.png", combined)
                imageio.imwrite(f"./data/transfer/pseudo_gt_{img_name}_task{t}_training_viz.png", colored_gt(combined))
    return


if __name__ == '__main__':
    main()