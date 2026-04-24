"""
run_fdu_pisi.py — Reproduce the FDU-PISI experiment from the paper.

Iterates over the triads specified by TRIAD_IDS in the 20-node ground-truth
network. For each triad, builds a structure-derived perturbation panel,
simulates time-series, trains a fresh PINN, and saves a checkpoint.

Set TRIAD_IDS to range(10) to reproduce the all-10-triads generality
experiment, or to a single range (e.g. range(7, 8)) to reproduce the
paper's primary target triad {1, 16, 18}. Set use_forcing=False in the
run_config block to reproduce the ablation experiment.
"""

import numpy as np
from pathlib import Path
import secrets
from helper import *
from utils import *

# ------------
# Configuration — edit these paths before running
BANK_DIR        = "./bank"          # directory containing the FDU motif bank
CHECKPOINT_DIR  = "./checkpoints"   # directory to save model checkpoints
TRIAD_IDS       = range(10)         # triads to run: range(10) = all; range(7,8) = paper target
# ------------

n_nodes = 20

triads = generate_all_triads()
net = build_fdu_network(N=n_nodes, triad_catalog=triads, M=10, seed=10)

print("=== GT triads ===")
print(net.triads[["triad_id", "n0", "n1", "n2", "template_barcode", "category", "panel",
                   "created_barcode", "created_category", "created_panel"]].to_string(index=False))

path = Path(BANK_DIR)
motif_barcode, motif_bank_alpha, motif_bank_beta = load_motifs_bank_memmap(base_path=path, N=n_nodes)

AMP = 1.5

def _build_triad_panel(N, nodes, panel_type, amp):
    """
    Per-triad perturbation panel from created_panel.
    Single-node conditions always included for outgoing-edge identifiability.
    """
    subset = sorted(nodes)
    if panel_type == "single":
        return make_single_node_prt_panel(N, subset=subset, amp=amp, wt_name="wt")
    elif panel_type == "opp":
        return make_sngl_opp_coprt_panel(N, subset=subset, amp=amp, wt_name="wt")
    elif panel_type == "same":
        return make_sngl_same_coprt_panel(N, subset=subset, amp=amp, wt_name="wt")
    elif panel_type == "opp+same":
        return make_all_prt_panel(N, subset=subset, amp=amp, wt_name="wt")
    else:
        raise ValueError(f"Unknown panel type: '{panel_type}'")

gamma  = np.full(n_nodes, 0.1)
g0     = np.full(n_nodes, 5.0)
kappa  = np.full(n_nodes, 2.0)
K      = np.full(n_nodes, 20.0)
t_e    = 100

t_on_act  = np.full(n_nodes, 0);   t_off_act = np.full(n_nodes, t_e)
t_on_inh  = np.full(n_nodes, 0);   t_off_inh = np.full(n_nodes, t_e)
t_on_prt  = np.full(n_nodes, 0);   t_off_prt = np.full(n_nodes, t_e)

time_windows_trn = [
    ("init",       (0,   0.1)),
    ("early_mid",  (1,   30)),
    ("early_end",  (40,  60)),
    ("end",        (70,  90)),
]
time_windows_vld = time_windows_trn
time_windows_tst = [("test", (0, t_e))]

n_trn = 100
n_vld = 25
n_tst = 100

for i in TRIAD_IDS:
    row = net.triads.iloc[i]

    triad_id   = int(row.triad_id)
    trgt_nodes = sorted([int(row.n0), int(row.n1), int(row.n2)])

    print(f"\n{'='*60}")
    print(f"Triad {triad_id}  nodes={trgt_nodes}  "
          f"created_barcode={row.created_barcode}  "
          f"category={row.created_category}  panel={row.created_panel}")
    if row.panel != row.created_panel:
        print(f"  NOTE: template_panel={row.panel} overridden by created_panel={row.created_panel}")
    print(f"{'='*60}")

    prt_list = _build_triad_panel(n_nodes, trgt_nodes, row.created_panel, amp=AMP)
    print(f"  Panel: {len(prt_list)} conditions")

    train_dataset, train_init, val_dataset, val_init, tst_dataset = build_pinn_splits(
        prt_list=prt_list,
        time_windows_trn=time_windows_trn,
        time_windows_vld=time_windows_vld,
        time_windows_tst=time_windows_tst,
        n_trn=n_trn, n_vld=n_vld, n_tst=n_tst,
        simulator=simulate_network,
        n_nodes=n_nodes,
        alpha=net.alpha, beta=net.beta,
        gamma=gamma, kappa=kappa, K=K, g0=g0,
        t_on_act=t_on_act, t_off_act=t_off_act,
        t_on_inh=t_on_inh, t_off_inh=t_off_inh,
        t_on_prt=t_on_prt, t_off_prt=t_off_prt,
        tau=1.0, t_s=0, t_e=t_e, n_steps=t_e * 10,
        seed_trn=None, seed_vld=None, seed_tst=None,
        eps=1e-3, verbose=False,
        normalize_time=False, device='cpu'
    )

    pinn_model = PINN(n_nodes=n_nodes, hidden_dim=512, num_layers=6,
                      dropout_rate=0.1, use_layernorm=True)
    reg_module = RegulatoryModule(
        n_nodes=n_nodes,
        motif_bank_alpha=motif_bank_alpha, motif_bank_beta=motif_bank_beta,
        kappa_init=kappa, K_init=K, gamma_init=gamma,
        learn_kappa=False, learn_K=False, learn_gamma=False,
    )

    _checkpoint_path = str(
        Path(CHECKPOINT_DIR) /
        (f"best_model_t{triad_id:02d}"
         f"_n{'_'.join(str(n) for n in trgt_nodes)}"
         f"_{row.created_barcode}_{row.created_category}"
         f"_noforcing"
         f"_{secrets.token_hex(2)}.pt")
    )

    run_config = dict(
        experiment="all10_triads_noforcing",
        triad_id=triad_id,
        trgt_nodes=trgt_nodes,
        created_barcode=row.created_barcode,
        created_category=row.created_category,
        created_panel=row.created_panel,
        n_nodes=n_nodes, seed=10, M=10,
        gamma=gamma.tolist(), g0=g0.tolist(), kappa=kappa.tolist(), K=K.tolist(),
        t_e=t_e, time_windows_trn=time_windows_trn,
        prt_list=[(name, vec.tolist()) for name, vec in prt_list],
        n_trn=n_trn, n_vld=n_vld, n_tst=n_tst,
        num_epochs=1000, entmax_start=1.0, entmax_end=1.6,
        batch_size=50, learning_rate=1e-4, patience=50,
        clip_grad=5.0, logvar_clip=150.0,
        forcing_r=1, forcing_K_fourier=4,
        forcing_t_scale=100.0, forcing_hidden=64,
        forcing_schedule_type="cosine",
        checkpoint_path=_checkpoint_path,
        verbose=True, use_forcing=False,
    )

    trained_model, trained_reg, history, best_epoch, trained_forcing = train_pinn(
        pinn_model=pinn_model, reg_module=reg_module,
        train_dataset=train_dataset, train_init=train_init,
        val_dataset=val_dataset, val_init=val_init,
        loss_fn=loss_fn,
        regulatory_function=regulatory_function,
        run_config=run_config,
    )

    print(f"  Triad {triad_id} done — checkpoint: {_checkpoint_path}")
