import torch
import torch.nn as nn
import torch.nn.functional as F


class SSNetLoss(nn.Module):
    def __init__(self, alpha=1.0, gamma=None, delta=0.2):
        super().__init__()
        self.ce_loss = nn.CrossEntropyLoss()
        self.reg_loss_fn = nn.SmoothL1Loss(reduction='mean')
        self.mse_loss = nn.MSELoss()
        self.mae_loss = nn.L1Loss()
        self.huber_loss = nn.HuberLoss(reduction='mean', delta=delta)
        self.gamma = float(alpha if gamma is None else gamma)
        self.alpha = self.gamma

    def forward(self, logits, s_pred, class_labels, distance_targets, mask=None):
        cls_loss = self.ce_loss(logits, class_labels)
        s_pred = s_pred.squeeze(1)
        if mask is None or mask.sum() == 0:
            reg_loss = torch.tensor(0., device=logits.device)
        else:
            reg_loss = self.huber_loss(s_pred[mask], distance_targets[mask])
        total_loss = cls_loss + self.gamma * reg_loss
        return total_loss, cls_loss, reg_loss

    def dual(self, logits_gt, logits_r, lp_pred, lp_gt, class_labels,
             mask=None, lam=1.0, beta=1.0):
        ce_gt = self.ce_loss(logits_gt, class_labels)
        ce_r = self.ce_loss(logits_r, class_labels)

        if mask is None or mask.sum() == 0:
            kl = torch.zeros((), device=logits_gt.device)
            reg = torch.zeros((), device=logits_gt.device)
        else:
            kl = F.kl_div(
                F.log_softmax(logits_r[mask], dim=1),
                F.softmax(logits_gt[mask].detach(), dim=1),
                reduction='batchmean')
            reg = self.huber_loss(lp_pred[mask], lp_gt[mask])

        total = ce_gt + lam * ce_r + beta * kl + self.gamma * reg
        return total, ce_gt, ce_r, kl, reg
