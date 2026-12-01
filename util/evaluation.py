import torch
from torch import nn, optim
from torch.nn import functional as F
from sklearn.metrics import roc_auc_score, log_loss, brier_score_loss, accuracy_score

import sklearn.metrics as sk

import numpy as np

def compute_acc_bin(conf_thresh_lower, conf_thresh_upper, conf, pred, true):
    """
    # Computes accuracy and average confidence for bin
    
    Args:
        conf_thresh_lower (float): Lower Threshold of confidence interval
        conf_thresh_upper (float): Upper Threshold of confidence interval
        conf (numpy.ndarray): list of confidences
        pred (numpy.ndarray): list of predictions
        true (numpy.ndarray): list of true labels    
    Returns:
        (accuracy, avg_conf, len_bin): accuracy of bin, confidence of bin and number of elements in bin.
    """
    true = np.asarray(true).reshape(-1)
    pred = np.asarray(pred).reshape(-1)
    conf = np.asarray(conf).reshape(-1)
    size = min(len(conf), len(pred), len(true))
    confidence = conf[:size]
    in_bin = (confidence > conf_thresh_lower) & (confidence <= conf_thresh_upper)
    count = np.count_nonzero(in_bin)
    if count == 0:
        return 0, 0, 0

    accuracy = np.count_nonzero(pred[:size][in_bin] == true[:size][in_bin]) / count
    return accuracy, confidence[in_bin].mean(), count


def ECE(conf, pred, true, bin_size = 0.1):
    
    """
    Expected Calibration Error
    
    Args:
        conf (numpy.ndarray): list of confidences
        pred (numpy.ndarray): list of predictions
        true (numpy.ndarray): list of true labels
        bin_size: (float): size of one bin (0,1)  # TODO should convert to number of bins?
        
    Returns:
        ece: expected calibration error
    """
    true = np.array(true).reshape(-1)  
    pred = np.array(pred).reshape(-1)
    conf = np.array(conf).reshape(-1)
    
    upper_bounds = np.arange(bin_size, 1+bin_size, bin_size)  # Get bounds of bins
    
    n = len(conf)
    ece = 0  # Starting error
    
    for conf_thresh in upper_bounds:  # Go through bounds and find accuracies and confidences
        acc, avg_conf, len_bin = compute_acc_bin(conf_thresh-bin_size, conf_thresh, conf, pred, true)  
        ece += np.abs(acc-avg_conf)*len_bin/n  # Add weigthed difference to ECE
        
    return ece
        
def OE(conf, pred, true, bin_size = 0.1):
    
    true = np.array(true).reshape(-1)  
    pred = np.array(pred).reshape(-1)
    conf = np.array(conf).reshape(-1)

    upper_bounds = np.arange(bin_size, 1+bin_size, bin_size)  # Get bounds of bins
    
    n = len(conf)
    ece = 0  # Starting error
    
    for conf_thresh in upper_bounds:  # Go through bounds and find accuracies and confidences
        acc, avg_conf, len_bin = compute_acc_bin(conf_thresh-bin_size, conf_thresh, conf, pred, true)  
        # print(acc, avg_conf, len_bin)
        if avg_conf > acc:
            ece += avg_conf * (avg_conf - acc) * len_bin / n 
        
    return ece

def MCE(conf, pred, true, bin_size = 0.1):

    """
    Maximal Calibration Error
    
    Args:
        conf (numpy.ndarray): list of confidences
        pred (numpy.ndarray): list of predictions
        true (numpy.ndarray): list of true labels
        bin_size: (float): size of one bin (0,1)  # TODO should convert to number of bins?
        
    Returns:
        mce: maximum calibration error
    """
    true = np.array(true).reshape(-1)  
    pred = np.array(pred).reshape(-1)
    conf = np.array(conf).reshape(-1)
    
    upper_bounds = np.arange(bin_size, 1+bin_size, bin_size)
    
    cal_errors = []
    
    for conf_thresh in upper_bounds:
        acc, avg_conf, len_bin = compute_acc_bin(conf_thresh-bin_size, conf_thresh, conf, pred, true)
        if len_bin>5:
            cal_errors.append(np.abs(acc-avg_conf))
        
    return max(cal_errors)
     

def _predictions_and_confidence(probs, normalize, is_spline):
    if is_spline:
        return np.argmax(probs[0], axis=1), probs[1]

    predictions = np.argmax(probs, axis=1)
    confidence = np.max(probs, axis=1)
    if normalize:
        confidence = confidence / np.sum(probs, axis=1)
    return predictions, confidence


def evaluate(probs, y_true, verbose=False, normalize=False, bins=15, is_spline=False):
    """Compute calibration and log loss metrics, optionally printing them."""
    predictions, confidence = _predictions_and_confidence(probs, normalize, is_spline)
    ece = ECE(confidence, predictions, y_true, bin_size=1 / bins)
    oe = OE(confidence, predictions, y_true, bin_size=1 / bins)
    loss = log_loss(y_true=y_true, y_pred=probs[0] if is_spline else probs)

    if verbose:
        print("\n🔹 Model Calibration Metrics 🔹")
        print("ECE:", ece)
        print("OE:", oe)
        print("Loss:", loss)


def calculate_ece(probs, y_true, normalize=False, bins=15, is_spline=False):
    predictions, confidence = _predictions_and_confidence(probs, normalize, is_spline)
    return ECE(confidence, predictions, y_true, bin_size=1 / bins)


def calculate_nll(outputs, targets):
    """
    Calculate the Negative Log-Likelihood (NLL) for the given outputs and targets.

    Args:
        outputs (numpy.ndarray): The predicted probabilities from the model (e.g., softmax outputs).
        targets (numpy.ndarray): The true labels.

    Returns:
        float: The calculated NLL.
    """
    # Convert numpy arrays to PyTorch tensors
    outputs_tensor = torch.tensor(outputs, requires_grad=True)
    targets_tensor = torch.tensor(targets, dtype=torch.long).view(-1)
    
    # Compute the negative log likelihood
    nll = F.nll_loss(torch.log(outputs_tensor), targets_tensor)
    
    # Return the NLL as a scalar
    return nll.item()
