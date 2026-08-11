import torch
import torch.nn as nn
from torch.func import vmap, functional_call, stack_module_state
from torch.utils.data import Dataset, DataLoader


class SharedMLP(nn.Module):
    def __init__(self, hidden_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, 3)
        )
    def forward(self, x): return self.net(x)


class SeparateNNs(nn.Module):
    def __init__(self, hidden_dim=128):
        super().__init__()
        def branch():
            return nn.Sequential(
                nn.Linear(3, hidden_dim), nn.SiLU(),
                nn.Linear(hidden_dim, hidden_dim), nn.SiLU(),
                nn.Linear(hidden_dim, hidden_dim), nn.SiLU(),
                nn.Linear(hidden_dim, hidden_dim), nn.SiLU(),
                nn.Linear(hidden_dim, 1)
            )
        self.net_S, self.net_I, self.net_R = branch(), branch(), branch()
    def forward(self, x):
        return torch.cat([self.net_S(x), self.net_I(x), self.net_R(x)], dim=1)


class ScenarioNet(nn.Module):
    """Per-scenario surrogate: t -> (S,I,R). beta and gamma are NOT inputs,
    so autodiff d/dt cannot leak gamma -- contamination is structurally impossible."""
    def __init__(self, hidden_dim=128):
        super().__init__()
        def make_branch():
            return nn.Sequential(
                nn.Linear(1, hidden_dim), nn.SiLU(),
                nn.Linear(hidden_dim, hidden_dim), nn.SiLU(),
                nn.Linear(hidden_dim, hidden_dim), nn.SiLU(),
                nn.Linear(hidden_dim, hidden_dim), nn.SiLU(),
                nn.Linear(hidden_dim, 1)
            )
        self.net_S = make_branch()
        self.net_I = make_branch()
        self.net_R = make_branch()
    def forward(self, t):
        return torch.cat([self.net_S(t), self.net_I(t), self.net_R(t)], dim=1)


# dataLoader helper
class SIRDataset(Dataset):
    def __init__(self, X, y): self.X = X; self.y = y
    def __len__(self): return len(self.X)
    def __getitem__(self, idx): return self.X[idx], self.y[idx]


def setup_device():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.benchmark = True
    print(f"Device: {device}")
    return device


def setup_vmap(device):
    # shared vmap base for scenario-net (architecture template for functional_call)
    _sn_base = ScenarioNet(hidden_dim=128).to(device)
    def _sn_fwd(p, b, t): return functional_call(_sn_base, (p, b), (t,))
    _sn_batched = vmap(_sn_fwd, in_dims=(0, 0, 0))
    return _sn_base, _sn_batched
