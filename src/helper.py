from __future__ import annotations
import itertools, pickle, random, re
import numpy as np
import anndata as ad
import pandas as pd
from scipy.integrate import solve_ivp
from scipy.special import expit
import torch
from torch.utils.data import Dataset
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from typing import List, Tuple, Union, Dict, Set, Any, Optional, Sequence, Mapping, Literal
from itertools import combinations
from pathlib import Path
from entmax import entmax_bisect
import networkx as nx
from itertools import product
try:
    import torch
    _HAS_TORCH = True
except Exception:
    _HAS_TORCH = False
from utils import PINNDataset
import warnings
import time
from dataclasses import dataclass

# ------------

def hill_active(x, kappa, K):
    """Activation Hill function (element-wise)."""
    return (x ** kappa) / (K + x ** kappa)

# ------------

def hill_inhibit(x, kappa, K):
    """Inhibition Hill function (element-wise)."""
    return K / (K + x ** kappa)

# ------------

def gate(t, t_on, t_off, tau=1.0):
    """Return a smooth temporal gate that is on between t_on and t_off."""
    if (t_on == t_off == 0) or (t_on < 0 and t_off < 0) or np.isnan(t_on) or np.isnan(t_off):
        return 1.0
    s_on = expit((t - t_on) / tau)
    s_off = expit((t - t_off) / tau)
    return s_on * (1 - s_off)

# ------------

def reg_function_gen(t, x, alpha, beta, prt, gamma, kappa, K, tau,
                        t_on_act, t_off_act, t_on_inh, t_off_inh, t_on_prt, t_off_prt):
    """Compute the time-derivative of all node states under the regulatory ODE."""
    x = np.maximum(x, 0)
    n_x = len(x)
    dGdt = np.zeros(n_x)
    for i in range(n_x):
        reg_sum = 0
        for j in range(n_x):
            act_gate = gate(t, t_on_act[j], t_off_act[j], tau)
            inh_gate = gate(t, t_on_inh[j], t_off_inh[j], tau)
            act =  hill_active(x[j], kappa[j], K[j])
            inh = hill_inhibit(x[j], kappa[j], K[j])
            reg_sum += alpha[i, j] * act_gate * act
            reg_sum +=  beta[i, j] * inh_gate * inh
        prt_gate = gate(t, t_on_prt[i], t_off_prt[i], tau)
        dGdt[i] = reg_sum + prt_gate*prt[i] - gamma[i]*x[i]
        dGdt[i] = max(dGdt[i], -x[i])
    return dGdt

# ------------

def convergence_event(eps=1e-3):
    """Return a terminal ODE event that fires when the system reaches steady state within eps."""
    def event(t, x, alpha, beta, prt, gamma, kappa, K, tau,
              t_on_act, t_off_act, t_on_inh, t_off_inh, t_on_prt, t_off_prt):
        """Evaluate the convergence criterion; zero crossing signals steady state."""
        dxdt = reg_function_gen(t, x, alpha, beta, prt, gamma, kappa, K, tau,
                                   t_on_act, t_off_act, t_on_inh, t_off_inh, t_on_prt, t_off_prt)
        return np.max(np.abs(dxdt)) - eps
    event.terminal = True
    event.direction = -1
    return event

# ------------

def simulate_network(n_nodes, alpha, beta, gamma, prt, g0, kappa, K, tau,
                            t_on_act, t_off_act, t_on_inh, t_off_inh, t_on_prt, t_off_prt,
                            t_s, t_e, n_steps, eps=1e-3):
    """Integrate the regulatory ODE from t_s to t_e and return the ODE solution object."""
    t_eval = np.linspace(t_s, t_e, n_steps)
    rhs = lambda t, x: reg_function_gen(t, x, alpha, beta, prt, gamma, kappa, K, tau,
                                           t_on_act, t_off_act, t_on_inh, t_off_inh, t_on_prt, t_off_prt)
    stop_event = convergence_event(eps)
    wrapped_event = lambda t, x: stop_event(t, x, alpha, beta, prt, gamma, kappa, K, tau,
                                            t_on_act, t_off_act, t_on_inh, t_off_inh, t_on_prt, t_off_prt)
    sol = solve_ivp(fun=rhs, t_span=(t_s, t_e), y0=g0, t_eval=t_eval, method='RK45',
                    events=wrapped_event)
    print("Integration successful:", sol.success)
    print("Stopped at t =", sol.t[-1])
    if sol.t_events[0].size > 0:
        print("Convergence detected at t =", sol.t_events[0][0])
    else:
        print("No convergence event triggered.")
    return sol

# ------------

def expression_t(solution, t_query):
    """Interpolate node states from an ODE solution at arbitrary query times."""
    t_query = np.array(t_query)
    x_t = np.array([
        np.interp(t_query, solution.t, solution.y[i])
        for i in range(solution.y.shape[0])
    ])
    return np.clip(x_t, 0, None)

# ------------

def create_dataset(x_t, t_query, condition, batch, perturbation=None):
    """Create an AnnData object from a simulated trajectory.

    Parameters
    ----------
    x_t : np.ndarray, shape (n_nodes, n_cells)
        State values at sampled time points.
    t_query : np.ndarray
        Sampled time points.
    condition : str
        Perturbation condition label.
    batch : str
        Time-window batch label.
    perturbation : np.ndarray or None
        Perturbation vector applied to the network.
    """
    n_nodes, n_cells = x_t.shape
    node_names = [f"node{i+1}" for i in range(n_nodes)]
    var = pd.DataFrame(index=node_names)
    cell_ids = [f"{batch}_cell_{i}" for i in range(n_cells)]
    obs = pd.DataFrame({'t_query': t_query, 'cell_id': cell_ids}, index=cell_ids)
    adata = ad.AnnData(X=x_t.T, obs=obs, var=var)
    adata.obs["condition"] = condition
    adata.obs["batch"] = batch
    if perturbation is None:
        perturbation = np.zeros(n_nodes, dtype=np.float32)
    else:
        perturbation = np.array(perturbation, dtype=np.float32)
        assert perturbation.shape[0] == n_nodes, "Perturbation vector length must match number of nodes"
    prt_mtx = np.tile(perturbation, (n_cells, 1))
    adata.obsm["perturbation"] = prt_mtx
    perturbed_nodes = [node_names[i] for i in range(n_nodes) if perturbation[i] != 0]
    if len(perturbed_nodes) == 0:
        adata.obs["perturbed_node"] = "none"
    elif len(perturbed_nodes) == 1:
        adata.obs["perturbed_node"] = perturbed_nodes[0]
    else:
        adata.obs["perturbed_node"] = [tuple(perturbed_nodes)] * n_cells
    return adata

# ------------

def generate_perturbation_batches(
    simulator,
    n_nodes: int,
    alpha: np.ndarray,
    beta: np.ndarray,
    gamma: Union[float, np.ndarray],
    kappa: Union[float, np.ndarray],
    K: Union[float, np.ndarray],
    g0: Union[float, np.ndarray],
    prt_list: List[Tuple[str, np.ndarray]],
    time_windows: List[Tuple[str, Tuple[float, float]]],
    t_on_act=None, t_off_act=None,
    t_on_inh=None, t_off_inh=None,
    t_on_prt=None, t_off_prt=None,
    tau: float = 1.0, t_s: float = 0, t_e: float = 100,
    n_steps: int = 1000, eps: float = 1e-3, N: int = 100,
    seed = None
) -> List[ad.AnnData]:
    """Simulate the network under each perturbation condition and time window, returning AnnData objects."""
    if seed is not None:
        np.random.seed(seed)
    adata_dict = {}
    t_query_dict = {
        batch_label: np.random.uniform(low=t_min, high=t_max, size=N)
        for batch_label, (t_min, t_max) in time_windows
    }
    time_index_map, indexed_t_query_dict = assign_time_index(t_query_dict)
    for cond_label, prt in prt_list:
        if prt is None or np.allclose(prt, 0.0):
            dashed_idx_cond = set()
        else:
            dashed_idx_cond = set(np.where(prt != 0.0)[0])
        sol = simulator(
            n_nodes=n_nodes, alpha=alpha, beta=beta, gamma=gamma, prt=prt,
            g0=g0, kappa=kappa, K=K,
            t_on_act=t_on_act if t_on_act is not None else np.zeros(n_nodes),
            t_off_act=t_off_act if t_off_act is not None else np.full(n_nodes, t_e),
            t_on_inh=t_on_inh if t_on_inh is not None else np.zeros(n_nodes),
            t_off_inh=t_off_inh if t_off_inh is not None else np.full(n_nodes, t_e),
            t_on_prt=t_on_prt if t_on_prt is not None else np.zeros(n_nodes),
            t_off_prt=t_off_prt if t_off_prt is not None else np.full(n_nodes, t_e),
            tau=tau, t_s=t_s, t_e=t_e, n_steps=n_steps, eps=eps
        )
        for batch_label, t_query in t_query_dict.items():
            x_t = expression_t(sol, t_query)
            composite_key = f"{batch_label}_{cond_label}"
            adata = create_dataset(x_t, t_query, condition=cond_label, batch=composite_key, perturbation=prt)
            adata.obs["t_index"] = indexed_t_query_dict[batch_label]
            adata_dict[composite_key] = adata
    return adata_dict

# ------------

def assign_time_index(t_query_dict):
    """Assign a unique integer index to each time point across all batches in t_query_dict."""
    all_times = np.concatenate(list(t_query_dict.values()))
    time_to_index = {t: idx for idx, t in enumerate(all_times)}
    indexed_t_query_dict = {
        batch_label: np.array([time_to_index[t] for t in t_arr])
        for batch_label, t_arr in t_query_dict.items()
    }
    return time_to_index, indexed_t_query_dict

# ------------

def exclusion_passes(alpha, beta, skip_null: bool = True):
    """
    Check if alpha / beta define a valid triadic motif (3-node FDU)
    under biologically motivated structural constraints.

    Conventions:
      - rows   = regulated nodes (targets)
      - cols   = regulators (sources)
      - alpha[i, j] = 1  -> node j activates node i
      - beta[i, j]  = 1  -> node j inhibits node i

    Parameters
    ----------
    alpha, beta : torch.Tensor, shape (N, N)
        Signed adjacency matrices for activation and inhibition.
    skip_null : bool
        If True, reject the null (all-zero) motif; if False, allow it.

    Returns
    -------
    bool
        True if the motif is a valid 3-node FDU (triad), False otherwise.
    """
    alpha_bool = alpha.bool()
    beta_bool  = beta.bool()
    nz = alpha_bool | beta_bool
    if not nz.any():
        return not skip_null
    if torch.any(torch.diag(alpha_bool)) or torch.any(torch.diag(beta_bool)):
        return False
    if torch.any(alpha_bool & beta_bool):
        return False
    upper_tri = torch.triu(torch.ones_like(nz, dtype=torch.bool), diagonal=1)
    nz_mutual = (nz & nz.T) & upper_tri
    if torch.any(nz_mutual):
        return False
    rows = torch.nonzero(nz.any(dim=1), as_tuple=False).flatten()
    cols = torch.nonzero(nz.any(dim=0), as_tuple=False).flatten()
    involved = torch.unique(torch.cat([rows, cols]))
    if involved.numel() != 3:
        return False
    deg = nz.sum(dim=1) + nz.sum(dim=0)
    if torch.any(deg[involved] < 2):
        return False
    return True

# ------------

def generate_fdus(skip_null: bool = True, include_unary: bool = True):
    """
    Generate all 3-node directed motif units (FDUs) under exclusion_passes,
    then optionally augment the bank with a small set of unary self-regulation
    motifs (diagonal-only patterns) to allow self-loops in the model if
    supported by the data.
    """
    fdu_bank = {}
    edge_positions = [(i, j) for i in range(3) for j in range(3)]
    edge_states = itertools.product([0, 1, 2], repeat=len(edge_positions))
    for idx, state in enumerate(edge_states):
        alpha = np.zeros((3, 3), dtype=np.float32)
        beta  = np.zeros((3, 3), dtype=np.float32)
        for (i, j), val in zip(edge_positions, state):
            if val == 1:
                alpha[i, j] = 1.0
            elif val == 2:
                beta[i, j] = 1.0
        alpha_t = torch.from_numpy(alpha)
        beta_t  = torch.from_numpy(beta)
        if not exclusion_passes(alpha_t, beta_t, skip_null=skip_null):
            continue
        state_str = ''.join(str(s) for s in state)
        is_null = all(s == 0 for s in state)
        prefix = "N" if is_null else "T"
        name = f"{prefix}{idx:03d}_s{state_str}"
        fdu_bank[name] = {"alpha": alpha_t, "beta": beta_t}
    if include_unary:
        if fdu_bank:
            existing_indices = [int(name[1:4]) for name in fdu_bank.keys()]
            next_idx = max(existing_indices) + 1
        else:
            next_idx = 0
        def add_unary(alpha_mat, beta_mat):
            """Add a single self-regulation (unary) FDU entry to fdu_bank."""
            nonlocal next_idx
            state_digits = []
            for (i, j) in edge_positions:
                if alpha_mat[i, j] == 1.0 and beta_mat[i, j] == 0.0:
                    val = 1
                elif beta_mat[i, j] == 1.0 and alpha_mat[i, j] == 0.0:
                    val = 2
                else:
                    val = 0
                state_digits.append(str(val))
            state_str = ''.join(state_digits)
            name = f"U{next_idx:03d}_s{state_str}"
            next_idx += 1
            fdu_bank[name] = {
                "alpha": torch.from_numpy(alpha_mat.astype(np.float32)),
                "beta":  torch.from_numpy(beta_mat.astype(np.float32)),
            }
        for k in range(3):
            a = np.zeros((3, 3), dtype=np.float32)
            b = np.zeros((3, 3), dtype=np.float32)
            a[k, k] = 1.0
            add_unary(a, b)
        for k in range(3):
            a = np.zeros((3, 3), dtype=np.float32)
            b = np.zeros((3, 3), dtype=np.float32)
            b[k, k] = 1.0
            add_unary(a, b)
    fdu_bank_alpha = torch.stack([v["alpha"] for v in fdu_bank.values()])
    fdu_bank_beta  = torch.stack([v["beta"]  for v in fdu_bank.values()])
    return fdu_bank, fdu_bank_alpha, fdu_bank_beta

# ------------

def generate_motifs_sets(motif_alpha, motif_beta, N, motif_name, skip_null: bool = True):
    """
    Ultra-optimized generation of all embeddings of a 3×3 motif into an N×N matrix.
    
    Args:
        motif_alpha (torch.Tensor): Activation matrix of shape [3, 3]
        motif_beta (torch.Tensor): Inhibition matrix of shape [3, 3]
        N (int): Target matrix size
        motif_name (str): Base name used in dictionary keys

    Returns:
        tuple: (motif_set, motif_set_alpha, motif_set_beta)
            - motif_set (dict): Maps keys to {"alpha": α, "beta": β}
            - motif_set_alpha (torch.Tensor): Shape [num_unique, N, N]
            - motif_set_beta (torch.Tensor): Shape [num_unique, N, N]
    """
    if motif_alpha.shape != (3, 3) or motif_beta.shape != (3, 3):
        raise ValueError("Motif matrices must be 3×3")
    if N < 3:
        raise ValueError("Target size N must be at least 3")
    device = motif_alpha.device
    motif_alpha = motif_alpha.to(device)
    motif_beta = motif_beta.to(device)
    edge_to_embedding = {}
    seen_codes = set()
    counter = 0
    counter = _generate_sliding_embeddings(
        motif_alpha, motif_beta, N, motif_name, edge_to_embedding, counter, seen_codes, skip_null=skip_null
    )
    counter = _generate_row_gapped_embeddings(
        motif_alpha, motif_beta, N, motif_name, edge_to_embedding, counter, seen_codes, skip_null=skip_null
    )
    counter = _generate_col_gapped_embeddings(
        motif_alpha, motif_beta, N, motif_name, edge_to_embedding, counter, seen_codes, skip_null=skip_null
    )
    counter = _generate_joint_gapped_embeddings(
        motif_alpha, motif_beta, N, motif_name, edge_to_embedding, counter, seen_codes, skip_null=skip_null
    )
    motif_set = {v["key"]: {"alpha": v["alpha"], "beta": v["beta"]}
                 for v in edge_to_embedding.values()}
    if not motif_set:
        return motif_set, torch.empty((0, N, N), device=device), torch.empty((0, N, N), device=device)
    alphas = [v["alpha"] for v in edge_to_embedding.values()]
    betas = [v["beta"] for v in edge_to_embedding.values()]
    motif_set_alpha = torch.stack(alphas)
    motif_set_beta = torch.stack(betas)
    return motif_set, motif_set_alpha, motif_set_beta

# ------------

def generate_motifs_bank(fdu_bank, N: int, verbose: bool = True, skip_null: bool = True, progress_every: int = 500):
    """
    Embed each 3×3 motif in `fdu_bank` into an N×N adjacency.

    - Triadic motifs (names starting with 'T'):
        Embedded via `generate_motifs_sets` and deduplicated by full
        (alpha, beta) signature across motifs.

    - Unary motifs (names starting with 'U'):
        Diagonal-only self-regulation motifs. They are embedded as
        self-loops on each node (for N > 3) or as a single embedding
        (for N == 3), and then deduplicated by (alpha, beta) like T
        motifs. Each embedding name carries a `_gXXXX` suffix to encode
        the node index.
    """
    motif_barcode = {}
    alpha_list = []
    beta_list = []
    seen_signatures = set()
    motif_index = 0
    def add_embedding_dedup(alpha_full: torch.Tensor,
                            beta_full: torch.Tensor,
                            name: str):
        """Global dedup by (alpha,beta) across all motifs."""
        nonlocal motif_index
        signature = (
            tuple(alpha_full.flatten().tolist()),
            tuple(beta_full.flatten().tolist()),
        )
        if signature in seen_signatures:
            return
        seen_signatures.add(signature)
        motif_barcode[motif_index] = name
        alpha_list.append(alpha_full.unsqueeze(0))
        beta_list.append(beta_full.unsqueeze(0))
        motif_index += 1
        if verbose and progress_every and (motif_index % int(progress_every) == 0):
            print(f"[generate_motifs_bank] unique embeddings so far: {motif_index} (last: {name})")
    for motif_name, motif_data in fdu_bank.items():
        alpha3 = motif_data["alpha"]
        beta3  = motif_data["beta"]
        device = alpha3.device
        start_idx = motif_index
        if verbose:
            print(f"{motif_name} started...")
        if motif_name.startswith("U"):
            if alpha3.shape != (3, 3) or beta3.shape != (3, 3):
                raise ValueError(f"Unary motif {motif_name} must be 3×3.")
            nz = (alpha3 != 0) | (beta3 != 0)
            diag_mask = torch.eye(3, dtype=torch.bool, device=device)
            nz_diag = nz[diag_mask]
            nz_off  = nz[~diag_mask]
            if nz_off.any():
                raise ValueError(
                    f"Unary motif {motif_name} has off-diagonal edges; "
                    "expected diagonal-only."
                )
            if not nz_diag.any():
                raise ValueError(
                    f"Unary motif {motif_name} has no diagonal edges; "
                    "expected at least one self-loop."
                )
            diag_idx = torch.nonzero(nz_diag, as_tuple=False).flatten()
            if diag_idx.numel() != 1:
                raise ValueError(
                    f"Unary motif {motif_name} has {diag_idx.numel()} diagonal "
                    "non-zeros; expected exactly 1."
                )
            k = int(diag_idx.item())
            if N == 3:
                alpha_full = alpha3.to(device)
                beta_full  = beta3.to(device)
                emb_name = f"{motif_name}_g0000"
                add_embedding_dedup(alpha_full, beta_full, emb_name)
                continue
            for i in range(N):
                aN = torch.zeros((N, N), dtype=alpha3.dtype, device=device)
                bN = torch.zeros((N, N), dtype=beta3.dtype, device=device)
                if alpha3[k, k] != 0:
                    aN[i, i] = alpha3[k, k]
                if beta3[k, k] != 0:
                    bN[i, i] = beta3[k, k]
                emb_name = f"{motif_name}_g{i:04d}"
                add_embedding_dedup(aN, bN, emb_name)
            continue
        g_bank, g_alpha, g_beta = generate_motifs_sets(
            motif_alpha=alpha3,
            motif_beta=beta3,
            N=N,
            motif_name=motif_name,
            skip_null=skip_null
        )
        for emb_name, alpha_full, beta_full in zip(g_bank.keys(), g_alpha, g_beta):
            add_embedding_dedup(alpha_full, beta_full, emb_name)
        if verbose:
            added = motif_index - start_idx
            print(f"[generate_motifs_bank] done {motif_name}: +{added} (total unique: {motif_index})")
    if not alpha_list:
        motif_bank_alpha = torch.empty((0, N, N))
        motif_bank_beta  = torch.empty((0, N, N))
        return motif_barcode, motif_bank_alpha, motif_bank_beta
    motif_bank_alpha = torch.cat(alpha_list, dim=0)
    motif_bank_beta  = torch.cat(beta_list, dim=0)
    return motif_barcode, motif_bank_alpha, motif_bank_beta

# ------------

def validate_pinn_inputs(
    train_dataset,
    val_dataset,
    init_target: torch.Tensor,
    verbose: bool = True
):
    """
    Validates the PINN input datasets and initial condition supervision.

    Parameters
    ----------
    train_dataset : PINNDataset
        Dataset used for training.
    val_dataset : PINNDataset
        Dataset used for validation.
    init_target : torch.Tensor
        Ground-truth node state values at t ≈ 0, shape (M, n_nodes).
    verbose : bool
        If True, prints summary of validation results.

    Raises
    ------
    ValueError
        If input shapes are inconsistent or required fields are missing.
    """
    for dataset, name in [(train_dataset, "Train"), (val_dataset, "Val")]:
        if not hasattr(dataset, "G_target"):
            raise ValueError(f"{name} dataset must have attribute `.G_target`")
        if not hasattr(dataset, "g0_pools"):
            raise ValueError(f"{name} dataset must include `g0_pools` per condition.")
        if len(dataset) == 0:
            raise ValueError(f"{name} dataset is empty.")
        for cond, pool in dataset.g0_pools.items():
            if pool.ndim != 2:
                raise ValueError(f"G₀ pool for condition '{cond}' is not 2D.")
            if pool.shape[1] != dataset.G_target.shape[1]:
                raise ValueError(
                    f"G₀ pool for condition '{cond}' has shape {pool.shape}, "
                    f"expected node count {dataset.G_target.shape[1]}"
                )
    if not isinstance(init_target, torch.Tensor):
        raise TypeError("`init_target` must be a torch.Tensor")
    if init_target.ndim != 2:
        raise ValueError("`init_target` must be 2D (cells × nodes)")
    if init_target.shape[1] != train_dataset.G_target.shape[1]:
        raise ValueError(
            f"init_target has {init_target.shape[1]} nodes, "
            f"expected {train_dataset.G_target.shape[1]}"
        )
    if verbose:
        print("✅ Input validation passed:")
        print(f"  - Train dataset: {len(train_dataset)} samples")
        print(f"  - Val dataset: {len(val_dataset)} samples")
        print(f"  - init_target shape: {init_target.shape}")
        print(f"  - Conditions in train: {list(train_dataset.g0_pools.keys())}")
        print(f"  - Conditions in val: {list(val_dataset.g0_pools.keys())}")

# ------------

def save_motifs_bank_memmap(motif_barcode, motif_bank_alpha, motif_bank_beta, base_path, N):
    """Save motif bank with memory-mapped arrays, including network size in filenames."""
    t0 = time.time()
    base_path = Path(base_path)
    print(f"[save_motifs_bank] STEP 0/3: preparing output dir: {base_path}")
    base_path.mkdir(exist_ok=True)
    barcode_file = base_path / f'barcode_N{N}.pkl'
    alpha_file = base_path / f'alpha_N{N}.npy'
    beta_file  = base_path / f'beta_N{N}.npy'
    print(f"[save_motifs_bank] targets:")
    print(f"  - barcode: {barcode_file}")
    print(f"  - alpha  : {alpha_file} | shape={tuple(motif_bank_alpha.shape)}")
    print(f"  - beta   : {beta_file}  | shape={tuple(motif_bank_beta.shape)}")
    def _check_file(path: Path, label: str) -> bool:
        """Verify that a file exists and is non-empty after saving, printing a warning if not."""
        if not path.exists():
            print(f"[save_motifs_bank][WARNING] {label} NOT found after save: {path}")
            return False
        size = path.stat().st_size
        if size <= 0:
            print(f"[save_motifs_bank][WARNING] {label} exists but is empty (0 bytes): {path}")
            return False
        print(f"[save_motifs_bank] check OK: {label} exists ({size/1024**2:.2f} MB)")
        return True
    print(f"[save_motifs_bank] STEP 1/3: saving barcode ({len(motif_barcode)} entries)")
    t1 = time.time()
    try:
        with open(barcode_file, "wb") as f:
            pickle.dump(motif_barcode, f, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"[save_motifs_bank] barcode saved in {time.time()-t1:.2f}s")
    except Exception as e:
        print(f"[save_motifs_bank][ERROR] failed to save barcode: {e}")
    _check_file(barcode_file, "barcode")
    print(f"[save_motifs_bank] STEP 2/3: saving alpha -> {alpha_file}")
    t2 = time.time()
    try:
        np.save(alpha_file, motif_bank_alpha.detach().cpu().numpy())
        print(f"[save_motifs_bank] alpha saved in {time.time()-t2:.2f}s")
    except Exception as e:
        print(f"[save_motifs_bank][ERROR] failed to save alpha: {e}")
    _check_file(alpha_file, "alpha")
    print(f"[save_motifs_bank] STEP 3/3: saving beta -> {beta_file}")
    t3 = time.time()
    try:
        np.save(beta_file, motif_bank_beta.detach().cpu().numpy())
        print(f"[save_motifs_bank] beta saved in {time.time()-t3:.2f}s")
    except Exception as e:
        print(f"[save_motifs_bank][ERROR] failed to save beta: {e}")
    _check_file(beta_file, "beta")
    print(f"[save_motifs_bank] DONE: total time {time.time()-t0:.2f}s")

# ------------

def load_motifs_bank_memmap(base_path, N):
    """Load motif bank with memory-mapped arrays using network size in filenames."""
    base_path = Path(base_path)
    barcode_file = base_path / f'barcode_N{N}.pkl'
    alpha_file = base_path / f'alpha_N{N}.npy'
    beta_file  = base_path / f'beta_N{N}.npy'
    with open(barcode_file, 'rb') as f:
        barcode = pickle.load(f)
    alpha = torch.from_numpy(np.load(alpha_file, mmap_mode='r').copy())
    beta  = torch.from_numpy(np.load(beta_file,  mmap_mode='r').copy())
    return barcode, alpha, beta

# ------------

def _extract_unary_motifs(motif_barcode, motif_bank_alpha, motif_bank_beta):
    """
    Extract all unary (self-regulation) motifs from a motif bank.

    Unary motifs have names starting with 'U' and encode single-node
    self-activating or self-inhibiting interactions (diagonal-only entries).
    They are embedded alongside triadic FDUs in the full bank to allow the
    model to represent self-regulation.

    Parameters
    ----------
    motif_barcode : dict[int -> str] or list of str
        Mapping from bank index to motif name. Triadic FDUs start with 'T',
        null motifs with 'N', and unary self-regulation motifs with 'U'.
    motif_bank_alpha : torch.Tensor, shape (K, N, N)
        Activating adjacency matrices for all K motifs embedded in an N-node system.
    motif_bank_beta : torch.Tensor, shape (K, N, N)
        Inhibiting adjacency matrices for all K motifs embedded in an N-node system.

    Returns
    -------
    unary_barcode : dict[int -> str]
        Index-to-name mapping for unary motifs only, reindexed from 0.
    unary_alpha : torch.Tensor, shape (K_u, N, N)
        Activating matrices for the K_u unary motifs.
    unary_beta : torch.Tensor, shape (K_u, N, N)
        Inhibiting matrices for the K_u unary motifs.
    unary_list : list of dict
        One entry per unary motif with keys: old_index, new_index, name, alpha, beta.
    """
    K = motif_bank_alpha.shape[0]
    assert K == motif_bank_beta.shape[0]

    def _name(i):
        return motif_barcode[i] if hasattr(motif_barcode, "items") else motif_barcode[i]

    unary_indices = [i for i in range(K) if str(_name(i)).startswith("U")]

    if not unary_indices:
        N = motif_bank_alpha.shape[1]
        empty_a = torch.empty((0, N, N), dtype=motif_bank_alpha.dtype)
        empty_b = torch.empty((0, N, N), dtype=motif_bank_beta.dtype)
        return {}, empty_a, empty_b, []

    unary_alpha = motif_bank_alpha[unary_indices]
    unary_beta  = motif_bank_beta[unary_indices]

    unary_barcode = {}
    unary_list = []
    for new_idx, old_idx in enumerate(unary_indices):
        name = str(_name(old_idx))
        unary_barcode[new_idx] = name
        unary_list.append({
            "old_index": old_idx,
            "new_index": new_idx,
            "name": name,
            "alpha": unary_alpha[new_idx],
            "beta":  unary_beta[new_idx],
        })

    return unary_barcode, unary_alpha, unary_beta, unary_list

# ------------

def validate_fdu_bank(motif_barcode, motif_bank_alpha, motif_bank_beta, skip_null=False):
    """
    Validate a saved FDU motif bank against structural criteria and print a summary report.

    Each motif is checked according to its name prefix:
      - T* (triadic FDUs): must pass exclusion_passes, which enforces no self-loops,
        no alpha/beta conflict on the same edge, exactly 3 nodes involved, and each
        involved node having degree >= 2.
      - N* (null motif): must have zero edges and zero involved nodes.
      - U* (unary self-regulation): must be diagonal-only, have exactly one involved
        node, at least one diagonal edge, and no alpha/beta conflict on the diagonal.
      - Other: treated as triadic and checked via exclusion_passes.

    Structural uniqueness is verified across the entire bank by checking for duplicate
    (alpha, beta) matrix pairs.

    Parameters
    ----------
    motif_barcode : dict[int -> str] or list of str
        Mapping from bank index to motif name.
    motif_bank_alpha : torch.Tensor, shape (K, N, N)
        Activating adjacency matrices for all K motifs.
    motif_bank_beta : torch.Tensor, shape (K, N, N)
        Inhibiting adjacency matrices for all K motifs.
    skip_null : bool
        Passed to exclusion_passes. Should match the value used during bank generation.

    Raises
    ------
    AssertionError
        If the alpha and beta banks have different lengths.
    """
    K = len(motif_bank_alpha)
    assert K == len(motif_bank_beta), "alpha/beta banks must have the same length"

    def _name(i):
        return motif_barcode[i] if isinstance(motif_barcode, dict) else str(i)

    triadic_violations = []
    null_violations    = []
    unary_violations   = []
    other_violations   = []

    for i in range(K):
        name  = _name(i)
        alpha = motif_bank_alpha[i]
        beta  = motif_bank_beta[i]
        nz    = alpha.bool() | beta.bool()

        if name.startswith("T"):
            if not exclusion_passes(alpha, beta, skip_null=skip_null):
                triadic_violations.append((name, "exclusion_passes=False"))
            continue

        if name.startswith("N"):
            n_edges = int(nz.sum().item())
            rows = torch.nonzero(nz.any(dim=1), as_tuple=False).flatten()
            cols = torch.nonzero(nz.any(dim=0), as_tuple=False).flatten()
            involved = torch.unique(torch.cat([rows, cols])) if rows.numel() + cols.numel() > 0 else torch.tensor([])
            if n_edges != 0:
                null_violations.append((name, f"has_edges={n_edges}"))
            elif involved.numel() != 0:
                null_violations.append((name, f"n_involved={involved.numel()}"))
            continue

        if name.startswith("U"):
            diag_mask = torch.eye(alpha.shape[0], dtype=torch.bool, device=alpha.device)
            if nz[~diag_mask].any():
                unary_violations.append((name, "has_off_diag"))
                continue
            if not nz[diag_mask].any():
                unary_violations.append((name, "no_diag"))
                continue
            rows = torch.nonzero(nz.any(dim=1), as_tuple=False).flatten()
            cols = torch.nonzero(nz.any(dim=0), as_tuple=False).flatten()
            involved = torch.unique(torch.cat([rows, cols]))
            if involved.numel() != 1:
                unary_violations.append((name, f"n_involved={involved.numel()}"))
                continue
            if torch.any(alpha.bool() & beta.bool() & diag_mask):
                unary_violations.append((name, "alpha_beta_conflict_diag"))
            continue

        if not exclusion_passes(alpha, beta, skip_null=skip_null):
            other_violations.append((name, "exclusion_passes=False"))

    num_triadic = sum(1 for i in range(K) if _name(i).startswith("T"))
    num_null    = sum(1 for i in range(K) if _name(i).startswith("N"))
    num_unary   = sum(1 for i in range(K) if _name(i).startswith("U"))
    num_other   = K - num_triadic - num_null - num_unary

    print(f"\nBank summary: {K} total motifs")
    print(f"  Triadic (T*): {num_triadic}  |  Null (N*): {num_null}  "
          f"|  Unary (U*): {num_unary}  |  Other: {num_other}")

    print(f"\nTriadic validity:  {num_triadic - len(triadic_violations)} pass, "
          f"{len(triadic_violations)} fail")
    if triadic_violations:
        for name, reason in triadic_violations[:10]:
            print(f"  FAIL {name}: {reason}")

    if num_null > 0:
        print(f"Null validity:     {num_null - len(null_violations)} pass, "
              f"{len(null_violations)} fail")
        if null_violations:
            for name, reason in null_violations[:10]:
                print(f"  FAIL {name}: {reason}")

    print(f"Unary validity:    {num_unary - len(unary_violations)} pass, "
          f"{len(unary_violations)} fail")
    if unary_violations:
        for name, reason in unary_violations[:10]:
            print(f"  FAIL {name}: {reason}")

    _, _, _, unary_list = _extract_unary_motifs(motif_barcode, motif_bank_alpha, motif_bank_beta)
    act_diag = []
    inh_diag = []
    for m in unary_list:
        a_idx = torch.where(torch.diag(m["alpha"]) > 0)[0].tolist()
        b_idx = torch.where(torch.diag(m["beta"])  > 0)[0].tolist()
        if len(a_idx) == 1 and len(b_idx) == 0:
            act_diag.append(a_idx[0])
        elif len(b_idx) == 1 and len(a_idx) == 0:
            inh_diag.append(b_idx[0])
    if act_diag or inh_diag:
        act_nodes = sorted(set(act_diag))
        inh_nodes = sorted(set(inh_diag))
        print(f"  Activating self-loops on {len(act_nodes)} nodes "
              f"({act_nodes[0]}–{act_nodes[-1]}); "
              f"inhibiting self-loops on {len(inh_nodes)} nodes "
              f"({inh_nodes[0]}–{inh_nodes[-1]}).")

    flat = torch.cat([motif_bank_alpha.view(K, -1), motif_bank_beta.view(K, -1)], dim=1)
    unique_rows, _, counts = torch.unique(flat, dim=0, return_inverse=True, return_counts=True)
    n_dup_groups = int((counts > 1).sum().item())
    print(f"\nStructural uniqueness: {unique_rows.shape[0]} unique / {K} total", end="")
    if n_dup_groups == 0:
        print(" — all motifs structurally unique.")
    else:
        print(f" — {n_dup_groups} duplicate groups detected.")

# ------------

def classify_triad(T):
    """
    Classify a 3x3 ternary-encoded triad T into:
      - P_coherent   : at least one parallel direct+indirect pair, all coherent
      - P_incoherent : at least one parallel direct+indirect pair, all incoherent
      - P_mixed      : at least one coherent and at least one incoherent parallel pair
      - S_positive   : no parallel pair; all simple cycles (if any) have positive sign
      - S_negative   : no parallel pair; at least one simple cycle has negative sign

    T is a 3x3 array-like with entries in {0,1,2},
    rows = targets, columns = sources:
      0 = no edge, 1 = positive, 2 = negative.
    """
    T = np.array(T, dtype=int)
    A = np.zeros_like(T, dtype=int)
    A[T == 1] = 1
    A[T == 2] = -1
    U = (T != 0).astype(int)
    U2 = U @ U
    n = 3
    parallel_pairs = []
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if U[i, j] == 1 and U2[i, j] >= 1:
                parallel_pairs.append((i, j))
    if parallel_pairs:
        coherence_signs = []
        for i, j in parallel_pairs:
            k = 3 - i - j
            s_dir = A[i, j]
            if s_dir == 0:
                continue
            if U[k, j] == 1 and U[i, k] == 1:
                s_rel = A[k, j] * A[i, k]
                coherence_signs.append(s_dir * s_rel)
        if not coherence_signs:
            return "P_mixed"
        if all(s > 0 for s in coherence_signs):
            return "P_coherent"
        if all(s < 0 for s in coherence_signs):
            return "P_incoherent"
        return "P_mixed"
    cycle_signs = []
    for (i, j, k) in [(0, 1, 2), (0, 2, 1)]:
        if A[j, i] != 0 and A[k, j] != 0 and A[i, k] != 0:
            cycle_signs.append(A[j, i] * A[k, j] * A[i, k])
    for (i, j) in [(0, 1), (1, 2), (0, 2)]:
        if A[j, i] != 0 and A[i, j] != 0:
            cycle_signs.append(A[j, i] * A[i, j])
    if not cycle_signs:
        return "S_positive"
    if any(s < 0 for s in cycle_signs):
        return "S_negative"
    return "S_positive"

# ------------

def assign_panel(T):
    """
    Assign the most appropriate co-perturbation regime for triad T.

    Returns one of:
      - "single"      : only single-node up/down panel needed (no parallel paths)
      - "opp"         : opposite-sign two-node co-perturbations suffice for relay cancellation
      - "same"        : same-sign two-node co-perturbations suffice for relay cancellation
      - "opp+same"    : polarity-complete panel (both regimes), required for Px
                        and also when different parallel pairs require different polarities

    Convention:
      * We always assume a minimal single-node panel is available.
      * The label encodes which two-node co-perturbation regime(s) should be included
        to support direct-vs-relayed attribution across the motif.
    """
    T = np.array(T, dtype=int)
    A = np.zeros_like(T, dtype=int)
    A[T == 1] = 1
    A[T == 2] = -1
    U = (T != 0).astype(int)
    n = 3
    regimes = set()
    has_coherent = False
    has_incoherent = False
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            k = 3 - i - j
            if U[i, j] == 1 and U[i, k] == 1 and U[k, j] == 1:
                a = A[k, j]
                b = A[i, k]
                c = A[i, j]
                if a == 0 or b == 0 or c == 0:
                    continue
                relay_sign = a * b
                if c == relay_sign:
                    has_coherent = True
                elif c == -relay_sign:
                    has_incoherent = True
                if a > 0:
                    regimes.add("opp")
                elif a < 0:
                    regimes.add("same")
    if not regimes and not (has_coherent or has_incoherent):
        return "single"
    if has_coherent and has_incoherent:
        return "opp+same"
    if regimes == {"opp"}:
        return "opp"
    if regimes == {"same"}:
        return "same"
    return "opp+same"



# ------------

def generate_all_triads():
    """
    Enumerate all 512 admissible triads.

    Returns
    -------
    triads : list of dicts
        Each dict has:
          - 'T'        : 3x3 numpy array (ternary encoding matrix)
          - 'id'       : 9-character string (row-major flattening of T)
          - 'category' : classification string (P_coherent, P_incoherent, P_mixed,
                         S_positive, or S_negative)
          - 'panel'    : recommended perturbation panel
                         ("single", "single+opp", "single+same", "single+opp+same")
    """
    triads = []
    offdiag_positions = [(0, 1), (0, 2),
                         (1, 0), (1, 2),
                         (2, 0), (2, 1)]
    for vals in product(range(3), repeat=6):
        T = np.zeros((3, 3), dtype=int)
        for (i, j), v in zip(offdiag_positions, vals):
            T[i, j] = v
        if (T[0, 1] == 0 and T[1, 0] == 0):
            continue
        if (T[1, 2] == 0 and T[2, 1] == 0):
            continue
        if (T[0, 2] == 0 and T[2, 0] == 0):
            continue
        triad_id = "".join(str(T[i, j]) for i in range(3) for j in range(3))
        category = classify_triad(T)
        panel = assign_panel(T)
        triads.append({
            "T": T,
            "id": triad_id,
            "category": category,
            "panel": panel,
        })
    return triads
UNORDERED_PAIRS = [(0, 1), (0, 2), (1, 2)]

# ------------

def triad_id_to_T(triad_id: str) -> np.ndarray:
    """Row-major 9-digit code -> (3,3) ternary matrix."""
    vals = [int(c) for c in triad_id]
    T = np.array(vals, dtype=int).reshape(3, 3)
    return T

# ------------

def build_fdu_maps(fdu_bank: dict):
    """
    Build:
      - code_to_Tfdu: map triadic tournament triad_id -> fdu_name (64 entries)
      - name_to_idx / idx_to_name: stable indexing over all 70 FDUs (for bitmasks)
    """
    fdu_names = sorted(fdu_bank.keys())
    name_to_idx = {name: i for i, name in enumerate(fdu_names)}
    idx_to_name = {i: name for name, i in name_to_idx.items()}
    code_to_Tfdu = {}
    for name in fdu_names:
        if not name.startswith("T"):
            continue
        if "_s" not in name:
            continue
        code = name.split("_s", 1)[1]
        if len(code) != 9:
            continue
        code_to_Tfdu[code] = name
    if len(code_to_Tfdu) != 64:
        raise ValueError(f"Expected 64 triadic tournament FDUs, found {len(code_to_Tfdu)}.")
    return code_to_Tfdu, name_to_idx, idx_to_name

# ------------

def compatible_tournament_codes_for_triad(triad_id: str):
    """
    Return all tournament codes consistent with triad_id.
    For each mutual pair, a tournament can choose either direction.
    For each single-direction pair, the direction is fixed.
    """
    T = triad_id_to_T(triad_id)
    per_pair_choices = []
    for i, j in UNORDERED_PAIRS:
        choices = []
        if T[i, j] != 0:
            choices.append((j, i, int(T[i, j])))
        if T[j, i] != 0:
            choices.append((i, j, int(T[j, i])))
        if len(choices) == 0:
            raise ValueError(f"Triad is not pairwise-connected for pair {i,j}: {triad_id}")
        per_pair_choices.append(choices)
    tournament_codes = []
    for picks in product(*per_pair_choices):
        Tt = np.zeros((3, 3), dtype=int)
        for src, tgt, s in picks:
            Tt[tgt, src] = s
        tournament_codes.append(T_to_triad_id(Tt))
    return tournament_codes

# ------------

def enumerate_superpositions_for_triad(
    triad_id: str,
    code_to_Tfdu: dict,
    mode: str = "minimal",
    as_bitmask: bool = False,
    name_to_idx: dict | None = None,
):
    """
    Enumerate FDU superpositions that union to triad_id.

    Parameters
    ----------
    mode:
      - "minimal": minimal decompositions (size 1 if m=0; else size 2, 2^m variants)
      - "all": all subsets of compatible tournaments whose union equals the triad
    as_bitmask:
      If True, return each superposition as a 70-bit integer mask (requires name_to_idx).

    Returns
    -------
    decomps : list
      Each element is either:
        - list[str] of FDU names (default), or
        - int bitmask if as_bitmask=True
    """
    if as_bitmask and name_to_idx is None:
        raise ValueError("as_bitmask=True requires name_to_idx.")
    tourn_codes = compatible_tournament_codes_for_triad(triad_id)
    tourn_names = [code_to_Tfdu[c] for c in tourn_codes]
    T = triad_id_to_T(triad_id)
    m = count_mutual_pairs(T)
    decomps = []
    if mode == "minimal":
        if m == 0:
            names = [code_to_Tfdu[triad_id]]
            if as_bitmask:
                mask = 0
                for nm in names:
                    mask |= (1 << name_to_idx[nm])
                return [mask]
            return [names]
        for i in range(len(tourn_codes)):
            for j in range(i + 1, len(tourn_codes)):
                u = union_triad_ids([tourn_codes[i], tourn_codes[j]])
                if u == triad_id:
                    names = [tourn_names[i], tourn_names[j]]
                    if as_bitmask:
                        mask = (1 << name_to_idx[names[0]]) | (1 << name_to_idx[names[1]])
                        decomps.append(mask)
                    else:
                        decomps.append(names)
        if as_bitmask:
            decomps = sorted(set(decomps))
        else:
            decomps = sorted({tuple(sorted(x)) for x in decomps})
            decomps = [list(t) for t in decomps]
        return decomps
    elif mode == "all":
        k = len(tourn_codes)
        for subset_mask in range(1, 1 << k):
            subset_codes = [tourn_codes[i] for i in range(k) if (subset_mask >> i) & 1]
            u = union_triad_ids(subset_codes)
            if u == triad_id:
                subset_names = [tourn_names[i] for i in range(k) if (subset_mask >> i) & 1]
                if as_bitmask:
                    mask = 0
                    for nm in subset_names:
                        mask |= (1 << name_to_idx[nm])
                    decomps.append(mask)
                else:
                    decomps.append(sorted(subset_names))
        if as_bitmask:
            decomps = sorted(set(decomps))
        else:
            decomps = sorted({tuple(x) for x in decomps})
            decomps = [list(t) for t in decomps]
        return decomps
    else:
        raise ValueError("mode must be 'minimal' or 'all'.")

# ------------

def build_triad_superposition_index(
    triads: list,
    fdu_bank: dict,
    mode: str = "minimal",
    as_bitmask: bool = True,
):
    """
    Build a dict mapping each triad_id to all FDU superpositions that reconstruct it.
    """
    code_to_Tfdu, name_to_idx, idx_to_name = build_fdu_maps(fdu_bank)
    out = {}
    for tr in triads:
        tid = tr["id"]
        decomps = enumerate_superpositions_for_triad(
            tid,
            code_to_Tfdu=code_to_Tfdu,
            mode=mode,
            as_bitmask=as_bitmask,
            name_to_idx=name_to_idx,
        )
        out[tid] = {
            "category": tr.get("category", None),
            "panel": tr.get("panel", None),
            "n_mutual": int(count_mutual_pairs(triad_id_to_T(tid))),
            "decompositions": decomps,
        }
    meta = {
        "name_to_idx": name_to_idx,
        "idx_to_name": idx_to_name,
        "mode": mode,
        "as_bitmask": as_bitmask,
    }
    return out, meta

# ------------

def decode_mask(mask: int, idx_to_name: dict[int, str]) -> list[str]:
    """
    Decode a bitmask into FDU names (and their ternary codes)
    """
    names = []
    i = 0
    while mask:
        if mask & 1:
            names.append(idx_to_name[i])
        mask >>= 1
        i += 1
    return names

# ------------

def fdu_name_to_code(name: str) -> str:
    """Extract the ternary state code string from an FDU name."""
    return name.split("_s", 1)[1] if "_s" in name else name

# ------------

def count_offdiag_edges(T: np.ndarray) -> int:
    """Count the number of non-zero off-diagonal entries in a 3x3 ternary matrix."""
    T = np.asarray(T)
    mask = np.ones((3, 3), dtype=bool)
    np.fill_diagonal(mask, False)
    return int(np.sum((T != 0) & mask))

# ------------

def build_pinn_splits(
    *,
    prt_list,
    time_windows_trn, time_windows_vld, time_windows_tst,
    n_trn: int = 75, n_vld: int = 25, n_tst: int = 100,
    simulator,
    n_nodes: int,
    alpha, beta, gamma, kappa, K, g0,
    t_on_act, t_off_act, t_on_inh, t_off_inh, t_on_prt, t_off_prt,
    tau: float = 1.0, t_s: float = 0, t_e: float = 100, n_steps: int = 1000, eps: float = 1e-3,
    seed_trn=None, seed_vld=None, seed_tst=None, plot: bool = False,
    normalize_time: bool = False, device: str = "cpu",
    verbose: bool = False,
):
    """
    Packs your fragmented dataset-generation code into one function.

    Returns:
      train_dataset, train_init, val_dataset, val_init, tst_dataset
    """
    def _make_init_and_main(adata_dic, split_name: str):
        """Split an adata dict into init and main PINNDatasets by key prefix."""
        init_list = [adata_dic[k] for k in adata_dic if str(k).startswith("init_")]
        main_list = [adata_dic[k] for k in adata_dic if not str(k).startswith("init_")]
        if len(init_list) == 0:
            raise ValueError(f"[{split_name}] No 'init_' entries found in adata_dic keys.")
        if len(main_list) == 0:
            raise ValueError(f"[{split_name}] No non-'init_' entries found in adata_dic keys.")
        init_adata = ad.concat(init_list)
        main_adata = ad.concat(main_list)
        init_ds = PINNDataset(adata=init_adata, normalize_time=normalize_time, device=device)
        main_ds = PINNDataset(adata=main_adata, normalize_time=normalize_time, device=device)
        return main_ds, init_ds
    def _report_condition_means(ds, name: str):
        """Print per-condition mean perturbation vector and sample counts for a dataset."""
        conditions_array = np.array(ds.conditions)
        perturb_tensor = torch.stack(ds.perturb)
        print(f"\n[{name}] n={len(ds)} | unique conditions={len(np.unique(conditions_array))}")
        for cond in np.unique(conditions_array):
            idxs = np.where(conditions_array == cond)[0]
            p_vectors = perturb_tensor[idxs]
            p_mean = p_vectors.mean(dim=0)
            print(f"{cond:<5} → mean P = {p_mean.numpy()},  count = {len(idxs)}")
    adata_dic_tr = generate_perturbation_batches(
        simulator=simulator, n_nodes=n_nodes,
        alpha=alpha, beta=beta, gamma=gamma,
        kappa=kappa, K=K, g0=g0,
        prt_list=prt_list,
        time_windows=time_windows_trn,
        t_on_act=t_on_act, t_off_act=t_off_act,
        t_on_inh=t_on_inh, t_off_inh=t_off_inh,
        t_on_prt=t_on_prt, t_off_prt=t_off_prt,
        tau=tau, t_s=t_s, t_e=t_e,
        n_steps=n_steps, eps=eps, N=n_trn,
        seed=seed_trn, plot=plot,
    )
    train_dataset, train_init = _make_init_and_main(adata_dic_tr, split_name="train")
    if verbose:
        print(train_init)
        print(train_dataset)
        _report_condition_means(train_init, "train_init")
        _report_condition_means(train_dataset, "train_dataset")
    adata_dic_val = generate_perturbation_batches(
        simulator=simulator, n_nodes=n_nodes,
        alpha=alpha, beta=beta, gamma=gamma,
        kappa=kappa, K=K, g0=g0,
        prt_list=prt_list,
        time_windows=time_windows_vld,
        t_on_act=t_on_act, t_off_act=t_off_act,
        t_on_inh=t_on_inh, t_off_inh=t_off_inh,
        t_on_prt=t_on_prt, t_off_prt=t_off_prt,
        tau=tau, t_s=t_s, t_e=t_e,
        n_steps=n_steps, eps=eps, N=n_vld,
        seed=seed_vld, plot=plot,
    )
    val_dataset, val_init = _make_init_and_main(adata_dic_val, split_name="val")
    if verbose:
        print(val_init)
        print(val_dataset)
        _report_condition_means(val_init, "val_init")
        _report_condition_means(val_dataset, "val_dataset")
    adata_dic_tst = generate_perturbation_batches(
        simulator=simulator, n_nodes=n_nodes,
        alpha=alpha, beta=beta, gamma=gamma,
        kappa=kappa, K=K, g0=g0,
        prt_list=prt_list,
        time_windows=time_windows_tst,
        t_on_act=t_on_act, t_off_act=t_off_act,
        t_on_inh=t_on_inh, t_off_inh=t_off_inh,
        t_on_prt=t_on_prt, t_off_prt=t_off_prt,
        tau=tau, t_s=t_s, t_e=t_e,
        n_steps=n_steps, eps=eps, N=n_tst,
        seed=seed_tst, plot=plot,
    )
    tst_adata = ad.concat(adata_dic_tst)
    tst_dataset = PINNDataset(adata=tst_adata, normalize_time=normalize_time, device=device)
    if verbose:
        print(tst_dataset)
        _report_condition_means(tst_dataset, "tst_dataset")
    return train_dataset, train_init, val_dataset, val_init, tst_dataset

# ------------

def make_single_node_prt_panel(
    N: int,
    subset: List[int],
    amp: float = 1.0,
    wt_name: str = "wt",
    prefix: str = "P",
) -> List[Tuple[str, np.ndarray]]:
    """Build a perturbation list with up and down single-node interventions for each node in subset."""
    prt_list = [(wt_name, np.zeros(N, dtype=float))]
    for k, i in enumerate(subset, start=1):
        v = np.zeros(N, dtype=float); v[i] = +amp
        prt_list.append((f"{prefix}{k}_up(n{i})", v))
        v = np.zeros(N, dtype=float); v[i] = -amp
        prt_list.append((f"{prefix}{k}_down(n{i})", v))
    return prt_list

# ------------

def make_same_sign_coprt_panel(
    N: int,
    subset: List[int],
    amp: float = 1.0,
    wt_name: str = "wt",
    prefix: str = "Pss",
) -> List[Tuple[str, np.ndarray]]:
    """
    Same-sign co-perturbation panel on all unordered pairs in `subset`.
    For each pair (i,j): include (+amp,+amp) and (-amp,-amp).
    """
    prt_list: List[Tuple[str, np.ndarray]] = [(wt_name, np.zeros(N, dtype=float))]
    pair_id = 1
    subset = list(map(int, subset))
    for a in range(len(subset)):
        for b in range(a + 1, len(subset)):
            i, j = subset[a], subset[b]
            v = np.zeros(N, dtype=float); v[i] = +amp; v[j] = +amp
            prt_list.append((f"{prefix}{pair_id}_upup(n{i},n{j})", v))
            v = np.zeros(N, dtype=float); v[i] = -amp; v[j] = -amp
            prt_list.append((f"{prefix}{pair_id}_downdown(n{i},n{j})", v))
            pair_id += 1
    return prt_list

# ------------

def make_opposite_sign_coprt_panel(
    N: int,
    subset: List[int],
    amp: float = 1.0,
    wt_name: str = "wt",
    prefix: str = "Pos",
) -> List[Tuple[str, np.ndarray]]:
    """
    Opposite-sign co-perturbation panel on all unordered pairs in `subset`.
    For each pair (i,j): include (+amp,-amp) and (-amp,+amp).
    """
    prt_list: List[Tuple[str, np.ndarray]] = [(wt_name, np.zeros(N, dtype=float))]
    pair_id = 1
    subset = list(map(int, subset))
    for a in range(len(subset)):
        for b in range(a + 1, len(subset)):
            i, j = subset[a], subset[b]
            v = np.zeros(N, dtype=float); v[i] = +amp; v[j] = -amp
            prt_list.append((f"{prefix}{pair_id}_updown(n{i},n{j})", v))
            v = np.zeros(N, dtype=float); v[i] = -amp; v[j] = +amp
            prt_list.append((f"{prefix}{pair_id}_downup(n{i},n{j})", v))
            pair_id += 1
    return prt_list

# ------------

def make_dual_polarity_coprt_panel(
    N: int,
    subset: List[int],
    amp: float = 1.0,
    wt_name: str = "wt",
    prefix_same: str = "Pss",
    prefix_opp: str = "Pos",
) -> List[Tuple[str, np.ndarray]]:
    """Combine same-sign and opposite-sign co-perturbation panels for all pairs in subset."""
    prt = [(wt_name, np.zeros(N, dtype=float))]
    prt += make_same_sign_coprt_panel(N, subset, amp=amp, wt_name="__skip__", prefix=prefix_same)[1:]
    prt += make_opposite_sign_coprt_panel(N, subset, amp=amp, wt_name="__skip__", prefix=prefix_opp)[1:]
    return prt

# ------------

def make_sngl_opp_coprt_panel(
    N: int,
    subset: List[int],
    amp: float = 1.0,
    wt_name: str = "wt",
    prefix_sngl: str = "sngl",
    prefix_opp: str = "opp",
) -> List[Tuple[str, np.ndarray]]:
    """Combine single-node and opposite-sign co-perturbation panels for nodes in subset."""
    prt = [(wt_name, np.zeros(N, dtype=float))]
    prt += make_single_node_prt_panel(N, subset, amp=amp, wt_name="__skip__", prefix=prefix_sngl)[1:]
    prt += make_opposite_sign_coprt_panel(N, subset, amp=amp, wt_name="__skip__", prefix=prefix_opp)[1:]
    return prt

# ------------

def make_sngl_same_coprt_panel(
    N: int,
    subset: List[int],
    amp: float = 1.0,
    wt_name: str = "wt",
    prefix_sngl: str = "sngl",
    prefix_same: str = "same",
) -> List[Tuple[str, np.ndarray]]:
    """Combine single-node and same-sign co-perturbation panels for nodes in subset."""
    prt = [(wt_name, np.zeros(N, dtype=float))]
    prt += make_single_node_prt_panel(N, subset, amp=amp, wt_name="__skip__", prefix=prefix_sngl)[1:]
    prt += make_same_sign_coprt_panel(N, subset, amp=amp, wt_name="__skip__", prefix=prefix_same)[1:]
    return prt

# ------------

def make_all_prt_panel(
    N: int,
    subset: List[int],
    amp: float = 1.0,
    wt_name: str = "wt",
    prefix_sngl: str = "Pss",
    prefix_same: str = "Pss",
    prefix_opp: str = "Pos",
) -> List[Tuple[str, np.ndarray]]:
    """Build a full perturbation panel combining single-node and all co-perturbation types."""
    prt = [(wt_name, np.zeros(N, dtype=float))]
    prt += make_single_node_prt_panel(N, subset, amp=amp, wt_name="__skip__", prefix=prefix_sngl)[1:]
    prt += make_dual_polarity_coprt_panel(N, subset, amp=amp, wt_name="__skip__", prefix_same=prefix_same, prefix_opp=prefix_opp)[1:]
    return prt

# ------------

def embed_signed_code_to_global(
    signed_code: str,
    N: int,
    nodes: List[int],
    dtype=float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Embed a 9-character ternary barcode into N-node alpha/beta matrices.

    nodes: 3 node indices (0-indexed). Always sorted internally so node order
           does not affect the result — consistent with build_fdu_network which
           stores created_barcode in sorted-node order.
    """
    if not isinstance(signed_code, str) or len(signed_code) != 9 or any(c not in "012" for c in signed_code):
        raise ValueError("signed_code must be a 9-character string over {0,1,2}.")
    if len(nodes) != 3 or len(set(nodes)) != 3:
        raise ValueError("nodes must be a list of 3 distinct indices.")
    nodes = sorted(map(int, nodes))
    if any(n < 0 or n >= N for n in nodes):
        raise ValueError(f"nodes must be within [0, {N-1}].")
    code = np.array([int(c) for c in signed_code], dtype=int).reshape(3, 3)
    if np.any(np.diag(code) != 0):
        raise ValueError("signed_code diagonal must be 0 (no self-edges within triad).")
    alpha_g = np.zeros((N, N), dtype=dtype)
    beta_g  = np.zeros((N, N), dtype=dtype)
    for i_local in range(3):
        for j_local in range(3):
            if i_local == j_local:
                continue
            i = nodes[i_local]
            j = nodes[j_local]
            if code[i_local, j_local] == 1:
                alpha_g[i, j] = 1.0
            elif code[i_local, j_local] == 2:
                beta_g[i, j] = 1.0
    return alpha_g, beta_g
@dataclass

# ------------

class FDUNetwork:
    """Container for a composed FDU network: global adjacency matrices, triad table, and motif usage counts."""
    alpha: np.ndarray
    beta: np.ndarray
    triads: pd.DataFrame
    motif_usage: pd.Series

# ------------

def _embed_fdu_into_global(
    alpha_g: np.ndarray,
    beta_g: np.ndarray,
    alpha_3: np.ndarray,
    beta_3: np.ndarray,
    nodes: List[int],
    disallow_edge_overlap: bool = True,
) -> bool:
    """
    Embed a 3x3 signed adjacency into global NxN adjacency using sign-consistent union.
    Returns False if embedding violates sign-consistency or (optionally) overlaps.
    """
    for i_local, i_global in enumerate(nodes):
        for j_local, j_global in enumerate(nodes):
            if i_global == j_global:
                continue
            a = alpha_3[i_local, j_local] > 0
            b = beta_3[i_local, j_local] > 0
            if not (a or b):
                continue
            if a and beta_g[i_global, j_global] > 0:
                return False
            if b and alpha_g[i_global, j_global] > 0:
                return False
            if disallow_edge_overlap and (alpha_g[i_global, j_global] > 0 or beta_g[i_global, j_global] > 0):
                return False
            alpha_g[i_global, j_global] = float(a) or alpha_g[i_global, j_global]
            beta_g[i_global, j_global]  = float(b) or beta_g[i_global, j_global]
    return True

# ------------

def _compute_deg(alpha: np.ndarray, beta: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return (in_degree, out_degree) counting signed edges in alpha/beta support."""
    support = (alpha > 0) | (beta > 0)
    indeg = support.sum(axis=1)
    outdeg = support.sum(axis=0)
    return indeg, outdeg

# ------------

def ternary_barcode_from_global(alpha_g, beta_g, nodes, *, order="sorted"):
    """Extract a 9-character ternary barcode for a 3-node triad from global adjacency matrices."""
    nodes = list(nodes)
    if order == "sorted":
        nodes = sorted(nodes)
    elif order != "given":
        raise ValueError("order must be 'sorted' or 'given'")
    A = alpha_g[np.ix_(nodes, nodes)]
    B = beta_g[np.ix_(nodes, nodes)]
    T = np.zeros((3, 3), dtype=int)
    T[A != 0] = 1
    T[B != 0] = 2
    both = (A != 0) & (B != 0)
    if np.any(both):
        raise ValueError("alpha and beta overlap on at least one directed edge within the induced triad.")
    return "".join(map(str, T.reshape(-1)))

# ------------

def build_fdu_network(
    N: int,
    triad_catalog: List[Dict[str, Any]],
    allowed_triad_indices: Optional[List[int]] = None,
    allowed_triad_ids: Optional[List[str]] = None,
    M: int = 8,
    max_deg: int = 3,
    max_triads_per_node: int = 2,
    disallow_edge_overlap: bool = True,
    seed: int = 0,
    max_attempts: int = 10000,
) -> FDUNetwork:
    """
    Build an N-node signed directed network as a sign-consistent union of M embedded triads
    sampled from a full triad catalog (e.g., 512 canonical ternary triads).

    The catalog triad matrix T is canonical ternary encoding:
      T[i,j] = 0 (no edge), 1 (activation), 2 (inhibition),
      with rows = targets and columns = sources (consistent with alpha[i,j] = j->i).
    """
    rng = np.random.default_rng(seed)
    K = len(triad_catalog)
    if K == 0:
        raise ValueError("triad_catalog is empty.")
    if allowed_triad_ids is not None:
        id_to_idx = {str(triad_catalog[i].get("id")): i for i in range(K)}
        allowed_triad_indices = [id_to_idx[x] for x in allowed_triad_ids if x in id_to_idx]
    if allowed_triad_indices is None:
        allowed_triad_indices = list(range(K))
    allowed_triad_indices = [int(i) for i in allowed_triad_indices if 0 <= int(i) < K]
    if len(allowed_triad_indices) == 0:
        raise ValueError("No allowed triads after filtering (allowed_triad_indices / allowed_triad_ids).")
    alpha_g = np.zeros((N, N), dtype=float)
    beta_g  = np.zeros((N, N), dtype=float)
    node_triads_count = np.zeros(N, dtype=int)
    triad_rows = []
    triad_id = 0
    attempts = 0
    while triad_id < M and attempts < max_attempts:
        attempts += 1
        nodes = rng.choice(N, size=3, replace=False).tolist()
        if np.any(node_triads_count[nodes] >= max_triads_per_node):
            continue
        k = int(rng.choice(allowed_triad_indices))
        entry = triad_catalog[k]
        T = np.asarray(entry["T"], dtype=int)
        if T.shape != (3, 3):
            raise ValueError(f"triad_catalog[{k}]['T'] must be 3x3; got {T.shape}")
        alpha_3 = (T == 1).astype(float)
        beta_3  = (T == 2).astype(float)
        alpha_tmp = alpha_g.copy()
        beta_tmp  = beta_g.copy()
        ok = _embed_fdu_into_global(
            alpha_tmp, beta_tmp,
            alpha_3=alpha_3, beta_3=beta_3,
            nodes=nodes,
            disallow_edge_overlap=disallow_edge_overlap,
        )
        if not ok:
            continue
        indeg, outdeg = _compute_deg(alpha_tmp, beta_tmp)
        if np.any(indeg > max_deg) or np.any(outdeg > max_deg):
            continue
        alpha_g, beta_g = alpha_tmp, beta_tmp
        node_triads_count[nodes] += 1
        triad_rows.append({
            "triad_id": triad_id,
            "n0": nodes[0], "n1": nodes[1], "n2": nodes[2],
            "motif_idx": k,
            "template_barcode": str(entry.get("id")),
            "signed_code": str(entry.get("id")),
            "category": entry.get("category", None),
            "panel": entry.get("panel", None),
        })
        triad_id += 1
    if triad_id < M:
        raise RuntimeError(
            f"Only placed {triad_id}/{M} triads after {attempts} attempts. "
            "Relax constraints: max_deg, max_triads_per_node, disallow_edge_overlap, or increase max_attempts."
        )
    triads_df = pd.DataFrame(triad_rows)
    triads_df["created_barcode"] = [
        ternary_barcode_from_global(alpha_g, beta_g, (r.n0, r.n1, r.n2), order="sorted")
        for r in triads_df.itertuples(index=False)
    ]
    triads_df["created_category"] = [
        classify_triad(np.array([int(c) for c in bc]).reshape(3, 3))
        for bc in triads_df["created_barcode"]
    ]
    _catalog_panel = {str(t["id"]): t.get("panel") for t in triad_catalog}
    triads_df["created_panel"] = triads_df["created_barcode"].map(_catalog_panel)
    usage = triads_df["template_barcode"].value_counts()
    return FDUNetwork(alpha=alpha_g, beta=beta_g, triads=triads_df, motif_usage=usage)

# ------------

def _to_numpy(a):
    """Convert a tensor or array-like to a numpy array."""
    if isinstance(a, torch.Tensor):
        return a.detach().cpu().numpy()
    return np.asarray(a)

# ------------

def _infer_n_nodes_from_input_dim(input_dim: int) -> int:
    """Infer node count from PINN input dimension, expecting the layout 1 + 2*n_nodes."""
    if (input_dim - 1) % 2 != 0:
        raise ValueError(f"Cannot infer n_nodes from input_dim={input_dim}. Expected 1+2n.")
    return (input_dim - 1) // 2
