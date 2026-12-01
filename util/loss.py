from torch.nn import functional as F


def js_loss_compute(pred, soft_targets, reduce=True):
    mean_distribution = (F.softmax(pred, dim=1) + F.softmax(soft_targets, dim=1)) / 2
    pred_kl = F.kl_div(F.log_softmax(pred, dim=1), mean_distribution, reduction="none")
    target_kl = F.kl_div(F.log_softmax(soft_targets, dim=1), mean_distribution, reduction="none")
    sample_loss = ((pred_kl + target_kl) / 2).sum(dim=1)
    return sample_loss.mean() if reduce else sample_loss
