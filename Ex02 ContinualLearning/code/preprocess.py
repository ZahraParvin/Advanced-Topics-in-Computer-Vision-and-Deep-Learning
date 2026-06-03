import imageio.v2 as imageio

from visualization import colored_gt
from solution import get_relevant_original_labels, get_cummulative_original_labels, modify_gt

from labels import NAMES

from samples import SAMPLE_NAMES


def main():
    setting = (4, 5) # 4-5 setting
    n_tasks = 1 + (19-setting[0]) // setting [1] # 4 tasks
    for t in range(n_tasks):

        print(f"Preprocessing data for task {t}...")

        # preprocess for training
        single_task_labels = get_relevant_original_labels(setting=setting, task=t)
        # preprocess for evaluation
        cumulated_task_labels = get_cummulative_original_labels(setting=setting, task=t)

        print("\tRelevant classes for this task: ")
        print("\t\t", [NAMES[id+1] for id in ([-1]+single_task_labels)])
        print("\tKnown classes after this task: ")
        print("\t\t", [NAMES[id+1] for id in ([-1]+cumulated_task_labels)])

        for img_name in SAMPLE_NAMES:
            # load gt
            gt = imageio.imread(f"./data/{img_name}_gtFine_labelTrainIds.png")
            # preprocess for training
            gt_for_training = modify_gt(gt, single_task_labels)
            imageio.imwrite(f"./data/preprocessed/gt_{img_name}_task{t}_training.png", gt_for_training)
            imageio.imwrite(f"./data/preprocessed/gt_{img_name}_task{t}_training_viz.png", colored_gt(gt_for_training))
            # preprocess for evaluation
            gt_for_testing = modify_gt(gt, cumulated_task_labels)
            imageio.imwrite(f"./data/preprocessed/gt_{img_name}_task{t}_testing.png", gt_for_testing)
            imageio.imwrite(f"./data/preprocessed/gt_{img_name}_task{t}_testing_viz.png", colored_gt(gt_for_testing))
    return


if __name__ == '__main__':
    main()