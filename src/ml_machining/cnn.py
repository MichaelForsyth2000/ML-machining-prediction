"""1D convolutional neural network that predicts tool wear from raw signal windows."""

import numpy as np
import torch
from torch import nn

WINDOW = 4096       # samples per training window (about 100 tooth passes)
WEAR_SCALE = 100.0  # the network predicts wear / 100, so targets are about 0 to 3


def get_device():
    """Use the Mac GPU (MPS) if available, otherwise the CPU."""
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def standardise(train, test):
    """Scale each channel to mean 0, std 1, using statistics from the training tools only."""
    mean = train.mean(axis=(0, 2), keepdims=True)
    std = train.std(axis=(0, 2), keepdims=True)
    return (train - mean) / std, (test - mean) / std


class WearCNN(nn.Module):
    """Four convolution blocks, then an average over time, then one output: wear."""

    def __init__(self, n_channels=7):
        super().__init__()

        def block(c_in, c_out):
            return nn.Sequential(
                nn.Conv1d(c_in, c_out, kernel_size=9, padding=4),
                nn.BatchNorm1d(c_out),
                nn.ReLU(),
                nn.MaxPool1d(4),
            )

        self.features = nn.Sequential(
            block(n_channels, 16), block(16, 32), block(32, 64), block(64, 64)
        )
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(64, 1))

    def forward(self, x):
        x = self.features(x)  # (batch, 64, WINDOW / 256)
        x = x.mean(dim=2)     # average over time: one value per filter
        return self.head(x).squeeze(1)


def random_windows(signals, wear, batch_size, rng):
    """Pick random cuts and a random 4096-sample window from each."""
    cuts = rng.integers(0, len(signals), batch_size)
    starts = rng.integers(0, signals.shape[2] - WINDOW, batch_size)
    x = np.stack([signals[c, :, s:s + WINDOW] for c, s in zip(cuts, starts)])
    return x, wear[cuts]


def train_cnn(signals, wear, n_steps=1500, batch_size=32, lr=1e-3, seed=0):
    """Train a fresh WearCNN on random windows and return it."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = get_device()
    model = WearCNN(signals.shape[1]).to(device)
    optimiser = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = nn.MSELoss()
    model.train()
    for step in range(1, n_steps + 1):
        x, y = random_windows(signals, wear / WEAR_SCALE, batch_size, rng)
        x = torch.from_numpy(x).to(device)
        y = torch.from_numpy(y.astype(np.float32)).to(device)
        optimiser.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        optimiser.step()
        if step % 250 == 0:
            print(f"  step {step}: loss {loss.item():.4f}")
    return model


@torch.no_grad()
def predict_cnn(model, signals, n_windows=8):
    """Predict each cut as the average over evenly spaced windows, in µm."""
    device = get_device()
    model.eval()
    starts = np.linspace(0, signals.shape[2] - WINDOW, n_windows).astype(int)
    preds = []
    for cut in signals:
        x = np.stack([cut[:, s:s + WINDOW] for s in starts])
        preds.append(model(torch.from_numpy(x).to(device)).mean().item())
    return np.array(preds) * WEAR_SCALE

