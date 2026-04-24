"""
generate_motif_bank.py — Generate and save the FDU motif bank.

Run this script once before running run_fdu_pinn.py. It constructs
the full FDU bank for an N-node system and saves it to BANK_DIR as
memory-mapped .npy files and a barcode .pkl file.

Generation time scales as O(N^3) and may take several minutes for N=20.
"""

from pathlib import Path
from helper import generate_fdus, generate_motifs_bank, save_motifs_bank_memmap, validate_fdu_bank

# ------------
# Configuration — edit these before running
N_NODES  = 20
BANK_DIR = "./bank"
# ------------

path = Path(BANK_DIR)
path.mkdir(parents=True, exist_ok=True)

fdu_bank, _, _ = generate_fdus(skip_null=False, include_unary=True)
print(f"Generated {len(fdu_bank)} FDU primitives.")

motif_barcode, motif_bank_alpha, motif_bank_beta = generate_motifs_bank(
    fdu_bank, N_NODES, skip_null=False
)
print(f"Bank size: {len(motif_barcode)} placements for N={N_NODES}.")
validate_fdu_bank(motif_barcode, motif_bank_alpha, motif_bank_beta, skip_null=False)

save_motifs_bank_memmap(motif_barcode, motif_bank_alpha, motif_bank_beta, base_path=path, N=N_NODES)
print(f"Bank saved to {path.resolve()}")
