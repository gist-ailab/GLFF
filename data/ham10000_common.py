import numpy as np


HAM10000_CLASS_MAPPING = {
    "MEL": 0,
    "NV": 1,
    "BCC": 2,
    "AKIEC": 3,
    "BKL": 4,
    "DF": 5,
    "VASC": 6,
}


def encode_labels(data, class_mapping):
    return data.iloc[:, 1:].idxmax(axis=1).map(class_mapping)


def apply_label_noise(labels, num_classes, noise_rate, seed):
    rng = np.random.RandomState(seed)
    labels = labels.to_numpy(copy=True)
    sample_count = len(labels)
    noisy_indices = rng.choice(sample_count, int(sample_count * noise_rate), replace=False)
    for index in noisy_indices:
        choices = [label for label in range(num_classes) if label != labels[index]]
        labels[index] = rng.choice(choices)
    return labels
