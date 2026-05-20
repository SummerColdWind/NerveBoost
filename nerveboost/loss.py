import torch


def gradient_magnitude(img):
    sobel_x = torch.tensor(
        [[1, 0, -1], [2, 0, -2], [1, 0, -1]],
        device=img.device,
        dtype=img.dtype,
    ).view(1, 1, 3, 3)
    sobel_y = sobel_x.transpose(2, 3)
    gx = torch.nn.functional.conv2d(img, sobel_x, padding=1)
    gy = torch.nn.functional.conv2d(img, sobel_y, padding=1)
    return torch.sqrt(gx**2 + gy**2 + 1e-6)


def nerve_gradient_loss(pred, target, mask):
    grad_pred = gradient_magnitude(pred)
    grad_gt = gradient_magnitude(target)
    return ((grad_pred - grad_gt).abs() * mask).mean()


def background_smoothness_loss(pred, mask):
    background = 1.0 - mask
    grad_x = torch.abs(pred[:, :, :, 1:] - pred[:, :, :, :-1])
    grad_y = torch.abs(pred[:, :, 1:, :] - pred[:, :, :-1, :])
    grad_x = grad_x * background[:, :, :, 1:]
    grad_y = grad_y * background[:, :, 1:, :]
    return (grad_x.mean() + grad_y.mean()) / 2


def weighted_l1_loss(pred, target, img, base_weight=1.0, diff_scale=5.0):
    l1_diff = torch.abs(pred - target)
    change_map = torch.abs(target - img)
    change_map = torch.where(change_map > 0.05, change_map, 0.0)
    weight = base_weight + diff_scale * change_map
    return (l1_diff * weight).mean()


class LossInterface(torch.nn.Module):
    def __init__(
        self,
        l1_weight=1.0,
        edge_weight=1.2,
        smooth_weight=1.0,
        contract_weight=0.5,
        diff_scale=5.0,
    ):
        super().__init__()
        self.l1_weight = l1_weight
        self.edge_weight = edge_weight
        self.smooth_weight = smooth_weight
        self.contract_weight = contract_weight
        self.diff_scale = diff_scale

    def forward(self, pred, img, mask, gamma):
        losses = {}
        losses["L1"] = weighted_l1_loss(pred, gamma, img, diff_scale=self.diff_scale)
        losses["Edge"] = nerve_gradient_loss(pred, gamma, mask)
        losses["Smooth"] = background_smoothness_loss(pred, mask)
        losses["Contract"] = -((pred * mask).mean() - (pred * (1 - mask)).mean())

        total_loss = (
            self.l1_weight * losses["L1"]
            + self.edge_weight * losses["Edge"]
            + self.smooth_weight * losses["Smooth"]
            + self.contract_weight * losses["Contract"]
        )
        losses["loss"] = total_loss
        return losses
