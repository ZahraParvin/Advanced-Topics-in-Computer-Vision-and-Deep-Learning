import time

import torch
from tqdm import tqdm

from solution import IncrementalClassifier


def main():
    setting = (4, 5) # 4-5 setting
    n_tasks = 1 + (19-setting[0]) // setting [1] # 2 tasks
    classifier = IncrementalClassifier(setting=setting)
    for t in range(n_tasks):
        print(f"Training loop for task {t}...")
        if t > 0:
            classifier.add_classifier(task=t)
            print(f"Classifier extended by {classifier.get_class_count(t)} new classes.")
        for _ in tqdm(range(100)):
            time.sleep(0.05)
        print(f"Training of task {t} completed.")
        print(f"Total number of known classes is {classifier.get_class_count()}.")
        l_sum = torch.sum(classifier(torch.rand(size=(256,))))
        print(f"The logits after training of task {t} sum up to {1 if torch.isclose(l_sum, torch.tensor(1.0)) else l_sum}.")
    return


if __name__ == '__main__':
    main()