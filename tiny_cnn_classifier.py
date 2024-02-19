import math
import pandas as pd
import numpy as np
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader, random_split
import pytorch_lightning as pl
from pytorch_lightning.loggers import TensorBoardLogger
from plotly import express as px
from plotly import graph_objects as go

# Set a seed for Pytorch's random functions.
# torch.manual_seed(1)
torch.set_printoptions(linewidth=1000, edgeitems=15, precision=1, sci_mode=False)


device = "cpu"
n_samples = 10000
sample_shape = [1, 30]
train_proportion = 0.7
batch_size = 5
max_epochs = 15
data_seed = 5  # 2

# Calculate how much samples to use for training
n_train_samples = round(n_samples * train_proportion)

# Create some random samples
samples = torch.rand(
    [n_samples] + sample_shape, generator=torch.Generator().manual_seed(data_seed)
)

targets = torch.zeros_like(samples)
starts = (
    samples.shape[2]
    - (
        torch.rand(samples.shape[0], generator=torch.Generator().manual_seed(data_seed))
        ** 2
        * samples.shape[2]
    ).ceil()
).long()
targets[torch.arange(starts.shape[0]), [0], starts] = 1
targets = targets.cumsum(dim=2)


max_value = 1
n_steps = 3
sawtooth = (
    torch.FloatTensor(n_samples)
    .uniform_(0.49999, 0.50001)[[slice(None)] + [None] * len(sample_shape)]
    .repeat(*([1] + list(sample_shape)))
    .cumsum(dim=-1)
    % 2
) / 2
# Add some random noise
sawtooth += torch.rand([n_samples] + sample_shape) * 0.05
# Set part of each sample to the original sample values
sawtooth[targets == 0] = samples[targets == 0]

# Slice targets to create a classification task
targets = targets[:, 0, sample_shape[-1] // 2]
print(targets)

# Set positive target regions to sawtooth
samples[targets == 1, ...] = sawtooth[targets == 1, ...]

print("A single sample:", samples[0])
print("Matching target:", targets[0])

# Create dataloaders, using a train / validation split
n_val_samples = n_samples - n_train_samples
train_samples, val_samples = random_split(
    samples,
    [n_train_samples, n_val_samples],
    generator=torch.Generator().manual_seed(data_seed),
)

train_dataset = TensorDataset(train_samples[:], targets[train_samples.indices])
val_dataset = TensorDataset(val_samples[:], targets[val_samples.indices])

train_dataloader = DataLoader(train_dataset, batch_size=batch_size)
val_dataloader = DataLoader(val_dataset, batch_size=batch_size)


class SimpleEstimator(pl.LightningModule):
    """Just a single convolution."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.conv1 = nn.Sequential(
            nn.Conv1d(
                in_channels=1,
                out_channels=1,
                kernel_size=3,
                padding=1,
            ),
            nn.LeakyReLU(),
            nn.MaxPool1d(kernel_size=3, stride=1, padding=1),
        )
        self.conv2 = nn.Sequential(
            nn.Conv1d(
                in_channels=1,
                out_channels=1,
                kernel_size=3,
                padding=1,
            ),
            nn.LeakyReLU(),
            nn.MaxPool1d(kernel_size=3, stride=1, padding=1),
        )
        self.dense = nn.Sequential(
            nn.Linear(30, 120),
            nn.LeakyReLU(),
            nn.BatchNorm1d(1),
            nn.Linear(120, 2),
            nn.Softmax(dim=-1),
        )

    def forward(self, input_x):
        x = self.conv1(input_x)
        x = self.conv2(x)
        x = self.dense(x + input_x)
        return x

    def training_step(self, batch, batch_idx):
        inputs, target = batch
        output = self(inputs)
        loss = torch.nn.functional.l1_loss(output[:, 0, 1], target)
        self.log("train/loss", loss)
        return loss

    def test_step(self, batch, batch_idx):
        inputs, target = batch
        output = self(inputs)
        loss = torch.nn.functional.l1_loss(output[:, 0, 1], target)
        self.log("test/loss", loss)
        return loss

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=1e-4)


def kaiming_init(model, name_substrings):
    for name, param in model.named_parameters():
        if not any([name_substring in name for name_substring in name_substrings]):
            continue
        if name.endswith(".bias"):
            param.data.fill_(1e-6)
        else:
            param.data.normal_(1e-6, math.sqrt(2) / math.sqrt(param.shape[1]))


model = SimpleEstimator()
kaiming_init(model, ["conv1.0", "conv2.0", "dense.0", "dense.3"])

fig = go.FigureWidget(
    px.line(pd.DataFrame({"train": [0]}), range_x=[0, max_epochs], log_y=True)
)


def update_figure(trainer, model):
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
print("Weight:", model.conv1._modules["0"].weight.detach())
print("Bias:", model.conv1._modules["0"].bias.detach())


fig


# Use a Pytorch Lightning Trainer to train the model
pl.Trainer(
    max_epochs=max_epochs,
    enable_progress_bar=False,
    callbacks=[loss_callback, update_figure_callback],
    accelerator="cpu",
    gradient_clip_val=0.5,
).fit(model, train_dataloader)


# Check the final weights and biases.
print("Weight:", model.conv1._modules["0"].weight.detach())
print("Bias:", model.conv1._modules["0"].bias.detach())

# Test the model on the validation data.
pl.Trainer().test(model, val_dataloader)


samples[10:30]


targets[10:30].int()


(model(samples[10:30]) >= 0.05).int()[:, 0, 1].detach()
