import pandas as pd
import numpy as np
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader, random_split
import pytorch_lightning as pl
from plotly import express as px
from plotly import graph_objects as go

from seeralgo.models import SeerModule

# Set a seed for Pytorch's random functions.
torch.manual_seed(0)


device = "cpu"
n_samples = 10000
sample_shape = [1, 4]
train_proportion = 0.7
batch_size = 5
max_epochs = 30

# Calculate how much samples to use for training
n_train_samples = round(n_samples * train_proportion)

# Create some random samples
samples = torch.rand([n_samples] + sample_shape)
print("A single sample:", samples[0])

# Create matching targets
# In this example, each target is just the sum of the values in the sample.
targets = (
    samples.sum(dim=list(range(1, 1 + len(sample_shape)))).unsqueeze(1).unsqueeze(1)
)
print("Matching target:", targets[0])

# Create dataloaders, using a train / validation split
n_val_samples = n_samples - n_train_samples
train_samples, val_samples = random_split(samples, [n_train_samples, n_val_samples])

train_dataset = TensorDataset(train_samples[:], targets[train_samples.indices])
val_dataset = TensorDataset(val_samples[:], targets[val_samples.indices])

train_dataloader = DataLoader(train_dataset, batch_size=batch_size)
val_dataloader = DataLoader(val_dataset, batch_size=batch_size)


class SimpleEstimator(pl.LightningModule):
    """Just a single convolution."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.conv1 = nn.Conv1d(in_channels=1, out_channels=1, kernel_size=4)

    def forward(self, x):
        x = self.conv1(x)
        return x

    def training_step(self, batch, batch_idx):
        inputs, target = batch
        output = self(inputs)
        loss = torch.nn.functional.l1_loss(output, target)
        self.log("train/loss", loss)
        return loss

    def test_step(self, batch, batch_idx):
        inputs, target = batch
        output = self(inputs)
        loss = torch.nn.functional.l1_loss(output, target)
        self.log("test/loss", loss)
        return loss

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=1e-4)


# Instantiate the model, with loss function and constant learning rate
model = SimpleEstimator()

fig = go.FigureWidget(
    px.line(pd.DataFrame({"train": [0]}), range_x=[0, max_epochs], log_y=True)
)


def update_figure(trainer, _):
    for line in fig.data:
        line.y = np.append(
            line.y, trainer.callback_metrics[f"{line.legendgroup}/loss"].cpu()
        )
        line.x = np.append(line.x, trainer.current_epoch)


update_figure_callback = pl.callbacks.LambdaCallback(on_train_epoch_end=update_figure)

# Create a callback to save the losses during training.
losses = []
loss_callback = pl.callbacks.LambdaCallback(
    on_train_epoch_end=lambda trainer, _: losses.append(
        trainer.callback_metrics["train/loss"]
    )
)

# Print the starting weights and biases. These are intialised randomly in nn.Conv1d.
print("Weight:", model.conv1.weight.detach())
print("Bias:", model.conv1.bias.detach())
fig


# Use a Pytorch Lightning Trainer to train the model
pl.Trainer(
    max_epochs=max_epochs,
    enable_progress_bar=False,
    callbacks=[loss_callback, update_figure_callback],
).fit(model, train_dataloader)


# Check the final weights and biases.
print("Weight:", model.conv1.weight.detach())
print("Bias:", model.conv1.bias.detach())

# Test the model on the validation data.
pl.Trainer().test(model, val_dataloader)
