import lightning as pl
import torch

from nerveboost.loss import LossInterface
from nerveboost.net import Net


class ModelInterface(pl.LightningModule):
    """PyTorch Lightning module for NerveBoost training and checkpoint I/O."""

    def __init__(
        self,
        lr=1e-4,
        l1_weight=1.0,
        edge_weight=1.2,
        smooth_weight=1.0,
        contract_weight=0.5,
        diff_scale=5.0,
    ):
        super().__init__()
        self.save_hyperparameters()
        self.net = Net()
        self.loss_fn = LossInterface(
            l1_weight=l1_weight,
            edge_weight=edge_weight,
            smooth_weight=smooth_weight,
            contract_weight=contract_weight,
            diff_scale=diff_scale,
        )

    def forward(self, x):
        return torch.sigmoid(self.net(x))

    def training_step(self, batch, batch_idx):
        img, mask, gamma = batch
        losses = self.loss_fn(self.forward(img), img, mask, gamma)
        self.log("train_loss", losses["loss"], prog_bar=True)
        return losses["loss"]

    def validation_step(self, batch, batch_idx):
        img, mask, gamma = batch
        losses = self.loss_fn(self.forward(img), img, mask, gamma)
        self.log("val_loss", losses["loss"], prog_bar=True)
        return losses["loss"]

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.hparams.lr)
