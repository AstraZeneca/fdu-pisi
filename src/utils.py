import os
import torch
import math
import torch.nn as nn
import pandas as pd
import numpy as np
from typing import Dict, Optional, Tuple, Callable
import torchsummary
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm, trange
import matplotlib.pyplot as plt
import torch.nn.functional as F
from entmax import entmax_bisect, entmax15
from collections import defaultdict

# ------------

class PINN(nn.Module):
    """PINN that predicts node state x(t) from inputs [t, x0, P]."""

    def __init__(self,
                 n_nodes: int,
                 hidden_dim: int,
                 num_layers: int = 4,
                 act: nn.Module = nn.Tanh(),
                 dropout_rate: float = 0.0,
                 use_layernorm: bool = False):
        """
        Initialise PINN architecture.

        Parameters
        ----------
        n_nodes : int
            Number of nodes (defines x0 and P dimensions).
        hidden_dim : int
            Width of hidden layers.
        num_layers : int
            Number of layers (input + hidden + output).
        act : nn.Module
            Activation function (e.g., Tanh, ReLU, Softplus).
        dropout_rate : float
            Dropout probability after hidden layers (default: 0.0).
        use_layernorm : bool
            Whether to apply LayerNorm after hidden layers.
        """
        super(PINN, self).__init__()

        self.n_nodes = n_nodes
        self.act_fn = act
        input_dim = 1 + 2 * n_nodes
        output_dim = n_nodes

        layers = []

        layers.append(nn.Linear(input_dim, hidden_dim))
        layers.append(type(self.act_fn)())
        if use_layernorm:
            layers.append(nn.LayerNorm(hidden_dim))
        if dropout_rate > 0:
            layers.append(nn.Dropout(dropout_rate))

        for _ in range(num_layers - 2):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(type(self.act_fn)())
            if use_layernorm:
                layers.append(nn.LayerNorm(hidden_dim))
            if dropout_rate > 0:
                layers.append(nn.Dropout(dropout_rate))

        layers.append(nn.Linear(hidden_dim, output_dim))

        self.net = nn.Sequential(*layers)
        self.net.apply(self._init_weights)

    def _init_weights(self, layer):
        """Initialise linear layer weights according to activation type."""
        if isinstance(layer, nn.Linear):
            if isinstance(self.act_fn, nn.Tanh):
                nn.init.xavier_uniform_(layer.weight)
            elif isinstance(self.act_fn, (nn.ReLU, nn.Softplus)):
                nn.init.kaiming_uniform_(layer.weight, nonlinearity='relu')
            else:
                nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass; returns predicted node states at time t.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape (batch_size, 1 + 2 * n_nodes).

        Returns
        -------
        torch.Tensor
            Predicted node state x(t), shape (batch_size, n_nodes).
        """
        return self.net(x)

# ------------

def hill_act(x: torch.Tensor, kappa: torch.Tensor, K: torch.Tensor) -> torch.Tensor:
    """Hill activation function (element-wise, stable)."""
    return (x ** kappa) / (K + x ** kappa)

# ------------

def hill_inhib(x: torch.Tensor, kappa: torch.Tensor, K: torch.Tensor) -> torch.Tensor:
    """Hill inhibition function (element-wise, stable)."""
    return K / (K + x ** kappa)

# ------------

def regulatory_function(x: torch.Tensor,
                        alpha: torch.Tensor,
                        beta: torch.Tensor,
                        kappa: torch.Tensor,
                        K: torch.Tensor) -> torch.Tensor:
    """
    Compute regulatory term f(x) = alpha * Hill_act(x) + beta * Hill_inhib(x).

    Parameters
    ----------
    x : torch.Tensor
        Node state predictions, shape (batch_size, n_nodes).
    alpha : torch.Tensor
        Activation matrix, shape (n_nodes, n_nodes).
    beta : torch.Tensor
        Inhibition matrix, shape (n_nodes, n_nodes).
    kappa : torch.Tensor
        Hill coefficients, shape (n_nodes,).
    K : torch.Tensor
        Saturation constants, shape (n_nodes,).

    Returns
    -------
    torch.Tensor
        Regulatory influence, shape (batch_size, n_nodes).
    """
    x = torch.clamp(x, min=0.0)

    kappa = kappa.view(1, -1)
    K = K.view(1, -1)

    xk = x.pow(kappa)
    denom = K + xk
    H_act = xk / denom
    H_inh = K / denom

    act_term = H_act @ alpha.T
    inh_term = H_inh @ beta.T

    return act_term + inh_term

# ------------

def tsallis_entropy(attn_weights, alpha=1.5):
    """Tsallis alpha-entropy of an attention weight vector."""
    return (1.0 - torch.sum(attn_weights ** alpha)) / (alpha - 1.0)

# ------------

def shannon_entropy(attn, alpha, eps=1e-12):
    """Shannon or Tsallis entropy depending on alpha; Shannon when alpha is approximately 1."""
    if abs(float(alpha) - 1.0) < 1e-8:
        p = attn.clamp_min(eps)
        return -(p * p.log()).sum()
    else:
        return (1.0 - torch.sum(attn ** alpha)) / (alpha - 1.0)

# ------------

def loss_fn(
    model: torch.nn.Module,
    params: Dict[str, torch.nn.Parameter],
    x: torch.Tensor,
    n_nodes: int,
    regulatory_function,
    data_target: torch.Tensor,
    init_target: Tuple[torch.Tensor, torch.Tensor],
    forcing: torch.nn.Module | None = None,
    forcing_lams: Dict[str, float] | None = None,
    create_graph: bool = True,
):
    """Compute the composite PINN loss including physics, data, init, and regularisation terms."""
    if forcing_lams is None:
        forcing_lams = {"energy": 1e-3, "smooth": 1e-4, "row_l2": 1e-4, "steal": 0.0}

    x = x.detach()

    t  = x[:, 0:1]
    x0 = x[:, 1 : 1 + n_nodes]
    P  = x[:, 1 + n_nodes : ]
    x_input = torch.cat([t, x0, P], dim=1)

    def f(inp):
        """Wrap PINN forward pass for JVP computation."""
        return model(inp)

    v = torch.zeros_like(x_input)
    v[:, 0:1] = 1.0

    x_pred, dxdt_pred = torch.autograd.functional.jvp(
        f, (x_input,), (v,),
        create_graph=create_graph,
        strict=True
    )

    loss_negative = (F.relu(-x_pred)).pow(2).mean()

    if forcing is not None:
        w_pred = forcing(t, P)

        def w_of_t(t_only):
            """Wrap forcing module for time-derivative JVP computation."""
            return forcing(t_only, P)

        v_t = torch.ones_like(t)
        _, dwdt_pred = torch.autograd.functional.jvp(
            w_of_t, (t,), (v_t,),
            create_graph=create_graph,
            strict=False
        )

        loss_w_energy = (w_pred.pow(2)).mean()
        loss_w_smooth = (dwdt_pred.pow(2)).mean()
        if hasattr(forcing, "B") and isinstance(forcing.B, torch.Tensor):
            loss_w_row = torch.norm(forcing.B, dim=1).mean()
        else:
            loss_w_row = w_pred.new_tensor(0.0)
        loss_w_steal = ((w_pred * P).sum(dim=1).pow(2)).mean()

    else:
        w_pred = 0.0
        loss_w_energy = 0.0
        loss_w_smooth = 0.0
        loss_w_row = 0.0
        loss_w_steal = 0.0

    fx = regulatory_function(x_pred, params["alpha"], params["beta"], params["kappa"], params["K"])
    rhs = fx - params["gamma"] * x_pred + P + w_pred
    loss_physics = (dxdt_pred - rhs).pow(2).mean()

    loss_data = (x_pred - data_target).pow(2).mean()

    x_init, x_target_init = init_target
    x_init = x_init.detach()
    x_pred_init = model(x_init)
    loss_init = (x_pred_init - x_target_init).pow(2).mean()

    loss_actinh = (params["alpha"] * params["beta"]).abs().mean()

    if float(params["entmax_alpha"]) == 1.0:
        loss_entropy = shannon_entropy(params["attn_weights"], params["entmax_alpha"])
    else:
        loss_entropy = tsallis_entropy(params["attn_weights"], alpha=params["entmax_alpha"])

    loss_knob = loss_physics.new_tensor(0.0)

    log_vars = params["log_vars"]
    parts = {
        "physics": loss_physics,
        "data":    loss_data,
        "init":    loss_init,
        "neg":     loss_negative,
        "actinh":  loss_actinh,
    }

    if forcing is not None:
        parts["knob"] = loss_knob

    total_loss = 0.0
    for name, loss_value in parts.items():
        lv = log_vars[name]
        total_loss += 0.5 * (torch.exp(-lv) * loss_value + lv)

    total_loss = total_loss \
        + forcing_lams["energy"] * loss_w_energy \
        + forcing_lams["smooth"] * loss_w_smooth \
        + forcing_lams["row_l2"] * loss_w_row \
        + forcing_lams["steal"]  * loss_w_steal

    metrics = {
        "total": total_loss.detach(),
        "physics": loss_physics.detach(),
        "data": loss_data.detach(),
        "init": loss_init.detach(),
        "neg": loss_negative.detach(),
        "entr": loss_entropy.detach(),
        "actinh": loss_actinh.detach(),
        "knob": loss_knob.detach(),
        "w_energy": torch.as_tensor(loss_w_energy).detach(),
        "w_smooth": torch.as_tensor(loss_w_smooth).detach(),
        "w_row": torch.as_tensor(loss_w_row).detach(),
        "w_steal": torch.as_tensor(loss_w_steal).detach(),
        **{f"lgvar_{k}": v.detach() for k, v in log_vars.items()},
    }

    return total_loss, metrics

# ------------

class RegulatoryModule(nn.Module):
    """Learnable regulatory module: motif attention aggregation plus per-node Hill parameters."""

    def __init__(self,
                 n_nodes: int,
                 motif_bank_alpha: torch.Tensor,
                 motif_bank_beta: torch.Tensor,
                 kappa_init: float = 2.0,
                 K_init: float = 1.0,
                 gamma_init: float = 0.1,
                 entmax_alpha_init: float = 1.5,
                 learn_kappa: bool = False,
                 learn_K: bool = False,
                 learn_gamma: bool = False,
                 ):
        """
        Initialise RegulatoryModule.

        Parameters
        ----------
        n_nodes : int
            Number of nodes in the regulatory network.
        motif_bank_alpha : torch.Tensor
            Precomputed activating motif bank, shape (n_motifs, n_nodes, n_nodes).
        motif_bank_beta : torch.Tensor
            Precomputed inhibiting motif bank, shape (n_motifs, n_nodes, n_nodes).
        kappa_init : float
            Initial Hill coefficient (per node).
        K_init : float
            Initial half-saturation constant (per node).
        gamma_init : float
            Initial decay rate (per node).
        entmax_alpha_init : float
            Initial entmax alpha for motif attention sparsity.
        learn_kappa : bool
            Whether to make kappa a learnable parameter.
        learn_K : bool
            Whether to make K a learnable parameter.
        learn_gamma : bool
            Whether to make gamma a learnable parameter.
        """
        super().__init__()

        self.n_nodes = n_nodes
        self.register_buffer("entmax_alpha_buf", torch.tensor(float(entmax_alpha_init)))

        self.register_buffer("motif_bank_alpha", motif_bank_alpha)
        self.register_buffer("motif_bank_beta", motif_bank_beta)
        self.num_motifs = motif_bank_alpha.shape[0]

        self.motif_logits = nn.Parameter(torch.zeros(self.num_motifs))
        self.alpha_gain_raw = nn.Parameter(torch.sigmoid(torch.ones(n_nodes, n_nodes)))
        self.beta_gain_raw  = nn.Parameter(torch.sigmoid(torch.ones(n_nodes, n_nodes)))

        def init_param(name, init_val, learnable):
            """Initialise a scalar per-node parameter as a buffer or nn.Parameter."""
            if isinstance(init_val, (float, int)):
                t = torch.full((n_nodes,), init_val, dtype=torch.float32)
            else:
                t = torch.tensor(init_val, dtype=torch.float32)
                assert t.shape[0] == n_nodes, f"{name} length must match nodes"

            if learnable:
                return nn.Parameter(t)
            else:
                self.register_buffer(name, t)
                return t

        self.kappa = init_param("kappa", kappa_init, learn_kappa)
        self.K     = init_param("K",     K_init,     learn_K)
        self.gamma = init_param("gamma", gamma_init, learn_gamma)

        self.log_vars = nn.ParameterDict({
            "physics": nn.Parameter(torch.tensor(-2.0)),
            "data": nn.Parameter(torch.tensor(-2.0)),
            "init": nn.Parameter(torch.tensor(0.0)),
            "actinh": nn.Parameter(torch.tensor(0.0)),
            "neg": nn.Parameter(torch.tensor(0.0)),
            "knob": nn.Parameter(torch.tensor(0.0)),
        })

    def set_entmax_alpha(self, aph: float):
        """Set the entmax sparsity parameter (checkpoint-safe)."""
        self.entmax_alpha_buf.fill_(float(aph))

    @property
    def entmax_alpha(self) -> float:
        """Return the current entmax alpha value."""
        return float(self.entmax_alpha_buf.item())

    def forward(self):
        """
        Aggregate motif bank via attention and return all parameters for loss computation.

        Returns a dictionary with alpha, beta, Hill parameters, log-variances,
        attention weights, entmax alpha, and the unperturbed node mask.
        """
        logits = self.motif_logits - self.motif_logits.mean()
        entmx = float(self.entmax_alpha_buf.item())
        if abs(entmx - 1.0) < 1e-12:
            attn = torch.softmax(logits, dim=0)
        else:
            attn = entmax_bisect(logits, alpha=entmx, dim=0)

        nz      = (attn > 1e-9).nonzero(as_tuple=True)[0]
        attn_nz = attn[nz]

        alpha_mask = torch.einsum("m,mij->ij", attn_nz, self.motif_bank_alpha[nz])
        beta_mask  = torch.einsum("m,mij->ij", attn_nz, self.motif_bank_beta[nz])

        alpha_gain = F.softplus(self.alpha_gain_raw)
        beta_gain  = F.softplus(self.beta_gain_raw)

        alpha = alpha_gain * alpha_mask
        beta  = beta_gain  * beta_mask

        return {
            "alpha": alpha,
            "beta": beta,
            "alpha_mask": alpha_mask,
            "beta_mask": beta_mask,
            "alpha_gain": alpha_gain,
            "beta_gain": beta_gain,
            "kappa": F.softplus(self.kappa) if isinstance(self.kappa, nn.Parameter) else self.kappa,
            "K":     F.softplus(self.K)     if isinstance(self.K, nn.Parameter)     else self.K,
            "gamma": F.softplus(self.gamma) if isinstance(self.gamma, nn.Parameter) else self.gamma,
            "log_vars": self.log_vars,
            "attn_weights": attn,
            "entmax_alpha": entmx,
        }

# ------------

def alpha_scheduler_fn(epoch: int, total_epochs: int = 500,
                       entmax_start: float = 1.3, entmax_end: float = 1.7,
                       schedule_type: str = "cosine") -> float:
    """Interpolate the entmax sparsity parameter from entmax_start to entmax_end over training."""
    progress = min(epoch / total_epochs, 1.0)

    if schedule_type == "linear":
        return entmax_start + (entmax_end - entmax_start) * progress
    elif schedule_type == "exponential":
        factor = (entmax_end / entmax_start) ** progress
        return entmax_start * factor
    elif schedule_type == "cosine":
        cos_progress = (1 - math.cos(math.pi * progress)) / 2
        return entmax_start + (entmax_end - entmax_start) * cos_progress
    else:
        raise ValueError(f"Unsupported schedule_type: {schedule_type}")

# ------------

class FourierTimeFeatures(nn.Module):
    """Deterministic Fourier features for scalar time t; produces [1, sin(2*pi*k*t), cos(2*pi*k*t)] for k=1..K."""

    def __init__(self, K: int, t_scale: float):
        """Initialise with K frequency components and a time normalisation scale."""
        super().__init__()
        self.K = K
        self.t_scale = float(t_scale)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """Return Fourier feature matrix of shape (N, 1+2K) for input time tensor t of shape (N,1)."""
        tau = t / self.t_scale
        k = torch.arange(1, self.K + 1, device=t.device, dtype=t.dtype)
        angles = 2.0 * math.pi * tau * k
        return torch.cat([torch.ones_like(tau), torch.sin(angles), torch.cos(angles)], dim=1)

# ------------

class LatentForcing(nn.Module):
    """
    Latent forcing module: w(t,P) = B z(t,P), where z(t,P) = A(P) phi(t).

    B is a learnable (n_nodes, r) mixing matrix; A(P) is a condition-conditioned
    coefficient network; phi(t) is a smooth Fourier time basis.
    """

    def __init__(self, n_nodes: int, r: int = 2, K_fourier: int = 4, t_scale: float = 80.0, hidden: int = 64):
        """Initialise LatentForcing with node count, rank, Fourier order, time scale, and hidden width."""
        super().__init__()
        self.n_nodes = n_nodes
        self.r = r
        self.phi = FourierTimeFeatures(K=K_fourier, t_scale=t_scale)
        self.M = 1 + 2 * K_fourier

        self.cond_net = nn.Sequential(
            nn.Linear(n_nodes, hidden),
            nn.Tanh(),
            nn.Linear(hidden, r * self.M),
        )

        self.B = nn.Parameter(0.01 * torch.randn(n_nodes, r))

    def forward(self, t: torch.Tensor, P: torch.Tensor) -> torch.Tensor:
        """Compute latent forcing w of shape (N, n_nodes) from time t and perturbation P."""
        phi_t = self.phi(t)
        A = self.cond_net(P).view(-1, self.r, self.M)
        z = torch.einsum("nrm,nm->nr", A, phi_t)
        w = z @ self.B.T
        return w

# ------------

def forcing_scheduler_fn(epoch: int, total_epochs: int,
                          energy_start: float = 1e-3, energy_end: float = 1e-4,
                          steal_start:  float = 1e-3, steal_end:  float = 1e-3,
                          smooth_start: float = 1e-3, smooth_end: float = 1e-4,
                          row_start:    float = 1e-3, row_end:    float = 1e-4,
                          schedule_type: str = "cosine") -> dict:
    """
    Smoothly interpolate all four forcing penalties from start to end over training.

    Replaces a step-function schedule with a continuous interpolation, eliminating
    abrupt changes at warmup boundaries. The primary mechanism for slowing forcing
    is a separate low-LR optimiser; these penalties are secondary stabilisers.

    Default values: energy 1e-3 to 1e-4, steal flat at 1e-3, smooth/row 1e-3 to 1e-4.
    """
    progress = min(epoch / max(total_epochs, 1), 1.0)
    if schedule_type == "cosine":
        t = (1.0 - math.cos(math.pi * progress)) / 2.0
    elif schedule_type == "linear":
        t = progress
    elif schedule_type == "exponential":
        t = (math.exp(progress) - 1.0) / (math.e - 1.0)
    else:
        raise ValueError(f"Unknown schedule_type: {schedule_type}")

    return {
        "energy": energy_start + (energy_end - energy_start) * t,
        "smooth": smooth_start + (smooth_end - smooth_start) * t,
        "row_l2": row_start   + (row_end   - row_start)   * t,
        "steal":  steal_start + (steal_end  - steal_start) * t,
    }

# ------------

def train_pinn(
    pinn_model: torch.nn.Module,
    reg_module: torch.nn.Module,
    train_dataset: torch.utils.data.Dataset,
    train_init: torch.utils.data.Dataset,
    val_dataset: torch.utils.data.Dataset,
    val_init: torch.utils.data.Dataset,
    loss_fn: callable,
    regulatory_function: callable,
    run_config: dict = None,
):
    """
    Train PINN and RegulatoryModule jointly; save the best checkpoint by validation loss.

    Parameters
    ----------
    pinn_model : torch.nn.Module
        PINN network predicting node states from [t, x0, P].
    reg_module : torch.nn.Module
        RegulatoryModule providing alpha, beta, and Hill parameters.
    train_dataset : Dataset
        Training set of (input, target) pairs.
    train_init : Dataset
        Training initial-condition pairs (x_init, x_target_init).
    val_dataset : Dataset
        Validation set of (input, target) pairs.
    val_init : Dataset
        Validation initial-condition pairs.
    loss_fn : callable
        Loss function accepting model, params, input, and targets.
    regulatory_function : callable
        ODE regulatory term f(x).
    run_config : dict or None
        All hyperparameters; keys listed below. None uses defaults.
    """
    _cfg = run_config or {}
    checkpoint_path       = _cfg.get("checkpoint_path",       "best_model.pt")
    verbose               = _cfg.get("verbose",               True)
    use_forcing           = _cfg.get("use_forcing",           True)
    n_nodes               = _cfg.get("n_nodes",               20)
    entmax_start          = _cfg.get("entmax_start",          1.0)
    entmax_end            = _cfg.get("entmax_end",            1.5)
    num_epochs            = _cfg.get("num_epochs",            2000)
    batch_size            = _cfg.get("batch_size",            50)
    learning_rate         = _cfg.get("learning_rate",         1e-4)
    patience              = _cfg.get("patience",              50)
    clip_grad             = _cfg.get("clip_grad",             5.0)
    logvar_clip           = _cfg.get("logvar_clip",           150.0)
    forcing_r             = _cfg.get("forcing_r",             1)
    forcing_K_fourier     = _cfg.get("forcing_K_fourier",     4)
    forcing_t_scale       = _cfg.get("forcing_t_scale",       100.0)
    forcing_hidden        = _cfg.get("forcing_hidden",        64)
    forcing_schedule_type = _cfg.get("forcing_schedule_type", "cosine")

    _log_path = os.path.splitext(checkpoint_path)[0] + ".log"
    _log_file = open(_log_path, "a", buffering=1)

    def _tlog(msg=""):
        """Print to stdout (flushed) and mirror to the run log file."""
        print(msg, flush=True)
        _log_file.write(str(msg) + "\n")

    if verbose:
        _tlog("\n" + "="*60)
        _tlog("Training Configuration:")
        _tlog("="*60)
        _tlog(f"  num_epochs:      {num_epochs}")
        _tlog(f"  logvar_clip:     {logvar_clip}")
        _tlog(f"  n_nodes:         {n_nodes}")
        _tlog(f"  entmax_start:    {entmax_start}")
        _tlog(f"  entmax_end:      {entmax_end}")
        _tlog(f"  batch_size:      {batch_size}")
        _tlog(f"  learning_rate:   {learning_rate}")
        _tlog(f"  patience:        {patience}")
        _tlog(f"  checkpoint_path: {checkpoint_path}")
        _tlog(f"  log_path:        {_log_path}")
        if use_forcing:
            _tlog(f"  use_forcing:     {use_forcing}")
            _tlog(f"  forcing_r:       {forcing_r}")
            _tlog(f"  forcing_K:       {forcing_K_fourier}")
            _tlog(f"  forcing_t_scale:     {forcing_t_scale}")
            _tlog(f"  forcing_hidden:      {forcing_hidden}")
            _tlog(f"  forcing_sched_type:  {forcing_schedule_type}")
        _tlog("="*60)
        if run_config is not None:
            _tlog("\nRun config (simulation parameters):")
            for k, v in run_config.items():
                _tlog(f"  {k}: {v}")
            _tlog("="*60)

    if use_forcing:
        forcing = LatentForcing(
            n_nodes=n_nodes,
            r=forcing_r,
            K_fourier=forcing_K_fourier,
            t_scale=forcing_t_scale,
            hidden=forcing_hidden
        )
        forcing_schedule_fn = lambda epoch: forcing_scheduler_fn(
            epoch, total_epochs=num_epochs, schedule_type=forcing_schedule_type
        )
        if verbose:
            _tlog(f"Created LatentForcing module (r={forcing_r}, K={forcing_K_fourier})")
    else:
        forcing = None
        forcing_schedule_fn = None

    optim_params = list(pinn_model.parameters()) + list(reg_module.parameters())
    if forcing is not None:
        optim_params += list(forcing.parameters())
    optimizer = torch.optim.Adam(optim_params, lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=10,
        threshold=1e-3, threshold_mode="rel", min_lr=1e-6
    )

    train_init_loader = DataLoader(train_init, batch_size=batch_size, shuffle=True)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    val_init_loader = DataLoader(val_init, batch_size=batch_size, shuffle=False)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    best_val_loss = float('inf')
    best_epoch = 0

    history = {"train": [], "val": [], "loss_components": [], "epoch": [],
               "alpha_eff_vec": [], "beta_eff_vec": []}

    for epoch in trange(1, num_epochs + 1, desc="Training Epochs"):
        pinn_model.train()
        reg_module.train()
        if forcing is not None:
            forcing.train()

        aph = alpha_scheduler_fn(
            epoch, total_epochs=num_epochs,
            entmax_start=entmax_start, entmax_end=entmax_end,
            schedule_type="cosine"
        )
        reg_module.set_entmax_alpha(aph)

        if forcing_schedule_fn is None:
            forcing_lams = None
        else:
            forcing_lams = forcing_schedule_fn(epoch)

        train_losses = []
        loss_components_epoch = []

        train_init_iter = iter(train_init_loader)
        for x_batch, target_batch in train_loader:
            reg_params = reg_module()
            try:
                init_inputs = next(train_init_iter)
            except StopIteration:
                train_init_iter = iter(train_init_loader)
                init_inputs = next(train_init_iter)

            optimizer.zero_grad()
            total_loss, loss_dict = loss_fn(
                model=pinn_model,
                params=reg_params,
                x=x_batch,
                n_nodes=n_nodes,
                regulatory_function=regulatory_function,
                data_target=target_batch,
                init_target=init_inputs,
                forcing=forcing,
                forcing_lams=forcing_lams,
            )
            total_loss.backward()

            if clip_grad is not None:
                torch.nn.utils.clip_grad_norm_(optim_params, max_norm=clip_grad)

            optimizer.step()

            if logvar_clip is not None:
                if logvar_clip <= 1.0:
                    raise ValueError("logvar_clip must be > 1.0 (e.g., 20, 100, 150).")
                lo = -math.log(float(logvar_clip))
                hi =  math.log(float(logvar_clip))
                with torch.no_grad():
                    for p in reg_module.log_vars.values():
                        p.clamp_(lo, hi)

            train_losses.append(total_loss.detach())
            loss_components_epoch.append(loss_dict)

        train_loss_avg = torch.stack(train_losses).mean().item()

        pinn_model.eval()
        reg_module.eval()
        if forcing is not None:
            forcing.eval()

        val_losses = []
        val_init_iter = iter(val_init_loader)

        with torch.no_grad():
            reg_params_val = reg_module()

        for x_batch, target_batch in val_loader:
            try:
                init_inputs = next(val_init_iter)
            except StopIteration:
                val_init_iter = iter(val_init_loader)
                init_inputs = next(val_init_iter)

            val_loss, _ = loss_fn(
                model=pinn_model,
                params=reg_params_val,
                x=x_batch,
                n_nodes=n_nodes,
                regulatory_function=regulatory_function,
                data_target=target_batch,
                init_target=init_inputs,
                forcing=forcing,
                forcing_lams=forcing_lams,
                create_graph=False,
            )
            val_losses.append(val_loss.detach())

        val_loss_avg = torch.stack(val_losses).mean().item()

        history["train"].append(train_loss_avg)
        history["val"].append(val_loss_avg)

        comp_avg = {}
        for k in loss_components_epoch[0].keys():
            comp_avg[k] = torch.stack([d[k] for d in loss_components_epoch]).mean().item()
        history["loss_components"].append(comp_avg)
        history["epoch"].append(epoch)

        with torch.no_grad():
            snap = reg_module()
            alpha_eff = snap["alpha"].detach().cpu()
            beta_eff  = snap["beta"].detach().cpu()
        history["alpha_eff_vec"].append(alpha_eff.reshape(-1).numpy())
        history["beta_eff_vec"].append(beta_eff.reshape(-1).numpy())

        scheduler.step(val_loss_avg)

        if verbose and epoch % 10 == 0:
            components = history["loss_components"][-1]
            current_lr = optimizer.param_groups[0]["lr"]
            msg = (
                f"Epoch {epoch:04d} | "
                f"Total: {components['total']:.3f} | "
                f"Physics: {components['physics']:.3f} | "
                f"Data: {components['data']:.3f} | "
                f"Init: {components['init']:.3f} | "
                f"Neg: {components['neg']:.3f} | "
                f"Entr: {components['entr']:.3f} | "
                f"ActInh: {components['actinh']:.3f} | "
                f"ColMask: {components['col']:.3f} | "
                f"Knob: {components['knob']:.3f} | "
            )
            for k in ["w_energy", "w_smooth", "w_row", "w_steal"]:
                if k in components:
                    msg += f"{k}: {components[k]:.3e} | "
            msg += " *||* ".join(
                [f"{k}: {components[k]:.3f}" for k in components if k.startswith("lgvar_")]
            )
            msg += f" | Val: {val_loss_avg:.4f} | Entmax-a: {aph:.3f} | LR: {current_lr:.2e}"
            _tlog(msg)

        if val_loss_avg < best_val_loss:
            best_val_loss = val_loss_avg
            best_epoch = epoch
            ckpt = {
                "model_state_dict": pinn_model.state_dict(),
                "reg_state_dict": reg_module.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "epoch": epoch,
                "best_epoch": best_epoch,
                "val_loss": best_val_loss,
                "history": history,
                "run_config": run_config,
            }
            if forcing is not None:
                ckpt["forcing_state_dict"] = forcing.state_dict()
            torch.save(ckpt, checkpoint_path)

        elif epoch - best_epoch >= patience:
            if verbose:
                _tlog(f"Early stopping at epoch {epoch} (best val_loss: {best_val_loss:.4f})")
            break

    device = next(pinn_model.parameters()).device
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    pinn_model.load_state_dict(checkpoint["model_state_dict"])
    reg_module.load_state_dict(checkpoint["reg_state_dict"])
    if forcing is not None and "forcing_state_dict" in checkpoint:
        forcing.load_state_dict(checkpoint["forcing_state_dict"])

    _log_file.close()
    return pinn_model, reg_module, history, best_epoch, forcing

# ------------

class PINNDataset(Dataset):
    """Dataset pairing PINN inputs [t, x_wt, P] with target node states, aligned by t_index."""

    def __init__(self, adata, normalize_time=False, device='cpu'):
        """Construct matched input-output pairs from an AnnData object."""
        self.device = device

        time = torch.tensor(adata.obs["t_query"].values, dtype=torch.float32, device=device).unsqueeze(1)
        perturb = torch.tensor(adata.obsm["perturbation"], dtype=torch.float32, device=device)
        x_data = torch.tensor(adata.X, dtype=torch.float32, device=device)
        batch_labels = adata.obs["batch"].values
        condition_labels = adata.obs["condition"].values
        t_indices = adata.obs["t_index"].values

        if normalize_time:
            t_min, t_max = time.min(), time.max()
            time = (time - t_min) / (t_max - t_min)

        self.paired = []
        self.conditions = []
        self.batches = []
        self.perturb = []

        wt_map = {}
        pert_map = defaultdict(list)

        for i in range(len(adata)):
            key = (batch_labels[i], t_indices[i])
            if condition_labels[i] == "wt":
                wt_map[key] = (time[i], x_data[i])
            else:
                pert_map[key].append((condition_labels[i], perturb[i], x_data[i]))

        suffixes = sorted(set(condition_labels) - {"wt"})

        for (batch, t_idx), (t_wt, x_wt) in wt_map.items():
            base = "_".join(batch.split("_")[:-1])

            p_zeros = torch.zeros_like(perturb[0])
            x_input = torch.cat([t_wt, x_wt, p_zeros], dim=0)
            self.paired.append((x_input, x_wt))
            self.conditions.append("wt")
            self.batches.append(batch)
            self.perturb.append(p_zeros)

            for suffix in suffixes:
                key_pert = (f"{base}_{suffix}", t_idx)
                for cond_label, p_vec, x_target in pert_map.get(key_pert, []):
                    x_input = torch.cat([t_wt, x_wt, p_vec], dim=0)
                    self.paired.append((x_input, x_target))
                    self.conditions.append(cond_label)
                    self.batches.append(f"{base}_{suffix}")
                    self.perturb.append(p_vec)

        print(f"Constructed {len(self.paired)} matched input-output pairs using t_index alignment.")

    def __len__(self):
        """Return the number of input-output pairs in the dataset."""
        return len(self.paired)

    def __getitem__(self, idx):
        """Return the input-output pair at position idx."""
        return self.paired[idx]

    def __repr__(self):
        """Return a concise string representation of the dataset."""
        return (f"PINNDataset(n_pairs={len(self)}, "
                f"input_dim={self.paired[0][0].shape[0]}, device='{self.device}')")
