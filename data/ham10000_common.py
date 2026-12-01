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
