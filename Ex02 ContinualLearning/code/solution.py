from typing import List, Tuple, Union
from labels import IDs
import torch
import numpy as np


def get_relevant_original_labels(setting: Tuple[int, int], task: int) -> List[int]:
    """
    Given a task ID, return the original train IDs that are relevant for that particular task.
    :param setting: The two values that define the class-incremental setting
    :param task: Task ID
    :return: Relevant train IDs
    """

    f = 0 if task == 0 else setting[0] + setting[1] * (task - 1)
    t = setting[0] + setting[1] * task

    labels = IDs[f:t]
    return labels


def get_cummulative_original_labels(setting: Tuple[int, int], task: int) -> List[int]:
    """
    Given a task ID, return the cummulated original train IDs that are known up to (including) a particular task.
    :param setting: The two values that define the class-incremental setting
    :param task: Current task ID
    :return: Relevant train IDs from task 0 until (including) the given task
    """
    labels = []

    for i in range(task + 1):
        labels += get_relevant_original_labels(setting=setting, task=i)

    return labels



def modify_gt(gt: np.ndarray[int], valid_ids: List[int]) -> np.ndarray[int]:
    """
    Given the dense ground truth segmentation mask and a list of valid original train IDs, set all invalid areas to the background class (ID = 0) and modify the original class label to fit.
    :param gt: 2D numpy array of ground truth labels
    :param valid_ids: List of valid training IDs
    :return: 2D numpy array of masked segmentation mask
    """
    new_gt = np.zeros_like(gt)

    for id in valid_ids:
        new_gt[gt == id] = id + 1

    return new_gt



class IncrementalClassifier(torch.nn.Module):
    """
    This class simulates a growing classification layer for incremental learning.
    With each task, a classifier is added to the collection.
    In the forward pass (training and evaluation), the final features are put through all classifiers and their output is concatenated.
    Finally, The combined output should be normalized jointly.
    """

    def __init__(self, setting: Tuple[int, int]):
        super().__init__()
        self.setting = setting
        self.input_dim = 256
        self.classifiers = torch.nn.ModuleList()
        self.classifiers.append(self.get_initial_classifier())

    def get_class_count(self, task: Union[int, None] = None):
        """Return the number of classes of specific task. If the task ID is not provided, return the cummulated sum of known classes."""
        if not task:
            count = 0
            for classifier in self.classifiers:
                count += classifier.weight.shape[0]
        else:
            classifier = self.classifiers[task]
            count = classifier.weight.shape[0]
        return count

    def get_initial_classifier(self) -> torch.nn.Linear:
        """
        Given the setting, return a linear layer that predicts logits for the appropriate number of classes in the initial task.
        """
        n_classes_initial_extended = (
            self.setting[0] + 1
        )  # +1 for the background. The background class is always at index 0 (like MiB)
        classifier = torch.nn.Linear(self.input_dim, n_classes_initial_extended)
        return classifier


    def add_classifier(self, task: int) -> None:
        """
        Based on the setting and task ID, return a linear layer that predicts logits for all classes of the current task.
        """
         # Here, the number of total tasks should be known as well, cause the last task can have less number of new classes that setting[1]
        n_new_classes = self.setting[1]
        classifier = torch.nn.Linear(self.input_dim, n_new_classes)
        init_classifier = self.classifiers[0]

        with torch.no_grad():
            # Copy weights and biases from the initial classifier's background class
            background_class_weights = init_classifier.weight[0].clone()
            background_class_bias = init_classifier.bias[0].clone()

            # Assigning weights and biases as nn.Parameters
            classifier.weight = torch.nn.Parameter(
                background_class_weights.unsqueeze(0).repeat(n_new_classes, 1)
            )
            classifier.bias = torch.nn.Parameter(
                background_class_bias.repeat(n_new_classes)
                - torch.log(torch.tensor(n_new_classes, dtype=torch.float))
            )  # source: MiB paper

        self.classifiers.append(classifier)
        return


    def forward(self, x) -> torch.Tensor:
        """
        Compute the task-wise logits for the input features and concatenate them.
        :param x: input features of dimension self.input_dim.
        :return: combined and normalized (softmax) logits for all existing classifiers.
        """
        logits = torch.tensor([])
        for classifier in self.classifiers:
            logits = torch.cat((logits, classifier(x)), dim=0)

        probs = torch.nn.functional.softmax(logits, dim=0)

        return probs



def taskwise_miou(ious: np.ndarray[float], setting: Tuple[int, int], task: int) -> float:
    """
    Given class-wise IoU values for the evaluation of a model after learning a task, compute the mean-IoU of a given known task, including background IoU.
    :param ious: class-wise IoU values for all classes. NaN if class is not known, or not part of the evaluation dataset.
    :param setting: The two values that define the class-incremental setting.
    :param task: Task ID of the task to compute the mIoU value for.
    :return: mean-IoU value for the given task ID.
    """
    start_class = setting[0] + task * setting[1]
    end_class = start_class + setting[1]
    relevant_classes = list(range(start_class, min(end_class, len(ious))))

    relevant_classes.insert(0, 0)  # Background class

    # Compute mean IoU for the relevant classes
    valid_ious = [ious[cls] for cls in relevant_classes if not np.isnan(ious[cls])]
    
    if len(valid_ious) == 0:
        return float('nan')  # No valid classes to evaluate
    return np.mean(valid_ious)


def transfer_labels(pred: np.ndarray[int], gt: np.ndarray[int]) -> np.ndarray[int]:
    """
    Given the previous prediction and corresponding ground truth maps for classes of the current task, combine both.
    :param pred: Prediction of the previous task
    :param gt: Ground truth for the current task exclusively
    :return: Modified ground truth, containing labels for all known classes
    """
    new_gt = np.copy(pred)

    mask = (gt != 255) #???? what is invalid ignore label
    new_gt[mask] = gt[mask]
    
    return new_gt
