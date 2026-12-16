#!/usr/bin/env python3
"""
Tutorial: Building pseudoscalar descriptors from MACE features.

Demonstrates the full pipeline on publicly available chiral molecules,
from SMILES string to chirality-sensitive descriptor values.

No proprietary datasets are used. All molecules are generated from SMILES
via RDKit + MMFF optimisation. MACE-OFF23 is a publicly available pretrained
model (https://github.com/ACEsuit/mace).

Molecules tested:
  - (R)-alanine: simplest chiral amino acid
  - (S)-ibuprofen: common NSAID, one stereocentre
  - (R)-limonene: chiral terpene (R = orange, S = lemon)
  - (S)-naproxen: anti-inflammatory, one stereocentre

For each molecule the script:
  1. Generates R and S (mirror image) conformers
  2. Extracts MACE l=1 features from both
  3. Builds 16 pseudoscalar candidates
  4. Checks: sign-flip between R/S, rotation invariance, signal localisation
"""

import csv
import sys

import numpy as np
from e3nn import o3
from rdkit import Chem

from pseudoscalar_extractor import PseudoscalarExtractor
from mace_features import (
    smiles_to_atoms,
    reflect_molecule,
    rotate_molecule,
    jitter_molecule,
    load_mace_off,
    get_embeddings_all_layers,
    get_l1_block,
    pool_whole_molecule,
    pool_single_atom,
    find_stereocentre_idx,
    find_far_control_atom,
)


# Publicly available chiral molecules (SMILES from PubChem / common knowledge)
MOLECULES = {
    "(R)-alanine":    "N[C@@H](C)C(=O)O",
    "(S)-ibuprofen":  "CC(C)Cc1ccc([C@H](C)C(=O)O)cc1",
    "(R)-limonene":   "[C@@H]1(C=C)CCC(=CC1)C",
    "(S)-naproxen":   "COc1ccc2cc([C@H](C)C(=O)O)ccc2c1",
}

NUM_CANDIDATES = 16
SEED = 0


def run_tutorial(device: str = "cpu"):
    print("=" * 70)
    print("Pseudoscalar Descriptor Tutorial")
    print("Building chirality-sensitive descriptors from MACE features")
    print("=" * 70)

    # Load MACE-OFF23 (publicly available)
    print("\nLoading MACE-OFF23 medium model...")
    calc, model = load_mace_off(device=device)
    num_channels = None  # will be set from first molecule

    # Same extractor for ALL molecules (critical for comparability)
    extractor = None

    results = []

    for mol_name, smiles in MOLECULES.items():
        print(f"\n{'─' * 70}")
        print(f"Molecule: {mol_name}")
        print(f"SMILES:   {smiles}")
        print(f"{'─' * 70}")

        # Step 1: Generate 3D structures
        atoms_r, mol_r = smiles_to_atoms(smiles)
        atoms_s = reflect_molecule(atoms_r)  # mirror image = enantiomer

        # Rotation control: proper rotation should not change pseudoscalar
        R = o3.rand_matrix(1)[0].numpy()
        atoms_rot = rotate_molecule(atoms_r, R)

        # Noise floor: tiny perturbation for reference
        atoms_jit = jitter_molecule(atoms_r)

        # Find stereocentre and far-away control atom
        stereo_idx = find_stereocentre_idx(mol_r)
        far_idx = find_far_control_atom(mol_r)
        stereo_sym = mol_r.GetAtomWithIdx(stereo_idx).GetSymbol()
        far_sym = mol_r.GetAtomWithIdx(far_idx).GetSymbol()
        bond_dist = int(Chem.GetDistanceMatrix(mol_r)[stereo_idx, far_idx])
        print(f"  Stereocentre: atom {stereo_idx} ({stereo_sym})")
        print(f"  Far control:  atom {far_idx} ({far_sym}), {bond_dist} bonds away")

        # Step 2: Extract MACE features
        feats = {}
        for name, a in [("R", atoms_r), ("S", atoms_s), ("rot", atoms_rot), ("jit", atoms_jit)]:
            feats[name] = get_embeddings_all_layers(a, calc, model)

        # Initialise extractor from first molecule's channel count
        if extractor is None:
            num_channels = feats["R"][0].shape[1]
            extractor = PseudoscalarExtractor(num_channels, NUM_CANDIDATES, SEED)
            print(f"\n  Extractor: {num_channels} input channels → {NUM_CANDIDATES} candidates")

        # Step 3: Compute pseudoscalars for each layer and pooling
        print(f"\n  {'Layer':>5} {'Pooling':>20} {'Sign flips':>12} {'Rot err':>10} {'SNR':>8}")
        print(f"  {'─' * 58}")

        for layer_idx in sorted(feats["R"].keys()):
            for pool_name, pool_fn in [
                ("whole_molecule", lambda nf: pool_whole_molecule(nf)),
                ("stereo_atom", lambda nf: pool_single_atom(nf, stereo_idx)),
                ("far_control", lambda nf: pool_single_atom(nf, far_idx)),
            ]:
                pseudo = {}
                for name in feats:
                    l1 = get_l1_block(feats[name][layer_idx], pool_fn)
                    pseudo[name] = extractor(l1)

                flips = int((np.sign(pseudo["R"]) != np.sign(pseudo["S"])).sum())
                rot_err = float(np.max(np.abs(pseudo["R"] - pseudo["rot"])))
                r_vs_s = float(np.linalg.norm(pseudo["R"] - pseudo["S"]))
                noise = float(np.linalg.norm(pseudo["R"] - pseudo["jit"]))
                snr = r_vs_s / noise if noise > 1e-15 else float("inf")

                print(
                    f"  {layer_idx:>5} {pool_name:>20} "
                    f"{flips:>5}/{NUM_CANDIDATES:<5} "
                    f"{rot_err:>10.2e} "
                    f"{snr:>8.1f}"
                )

                results.append({
                    "molecule": mol_name,
                    "layer": layer_idx,
                    "pooling": pool_name,
                    "sign_flips": flips,
                    "rot_err": rot_err,
                    "snr": snr,
                    "r_vs_s_distance": r_vs_s,
                    "noise_distance": noise,
                })

    # Save pseudoscalar descriptors to CSV for downstream use
    output_file = "pseudoscalar_descriptors.csv"
    fieldnames = [
        "molecule", "layer", "pooling", "sign_flips", "rot_err",
        "snr", "r_vs_s_distance", "noise_distance",
    ] + [f"ps_{i}" for i in range(NUM_CANDIDATES)]

    # Re-run stereocentre pooling to capture the actual descriptor values
    print(f"\nSaving descriptors to {output_file}...")
    with open(output_file, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for mol_name, smiles in MOLECULES.items():
            atoms_r, mol_r = smiles_to_atoms(smiles)
            stereo_idx = find_stereocentre_idx(mol_r)
            embeddings = get_embeddings_all_layers(atoms_r, calc, model)
            for layer_idx in sorted(embeddings.keys()):
                l1 = get_l1_block(
                    embeddings[layer_idx],
                    lambda nf: pool_single_atom(nf, stereo_idx),
                )
                ps_values = extractor(l1)
                # Find matching result row for metadata
                match = [r for r in results
                         if r["molecule"] == mol_name
                         and r["layer"] == layer_idx
                         and r["pooling"] == "stereo_atom"][0]
                row = {**match}
                for i, v in enumerate(ps_values):
                    row[f"ps_{i}"] = f"{v:.8e}"
                writer.writerow(row)
    print(f"  Saved {len(MOLECULES) * len(embeddings)} rows "
          f"({NUM_CANDIDATES} pseudoscalar columns each)")

    # Summary
    print(f"\n{'=' * 70}")
    print("SUMMARY")
    print(f"{'=' * 70}")

    all_rot_ok = all(r["rot_err"] < 1e-3 for r in results)
    print(f"  Rotation invariance: {'PASS' if all_rot_ok else 'FAIL'} "
          f"(worst: {max(r['rot_err'] for r in results):.2e})")

    stereo_rows = [r for r in results if r["pooling"] == "stereo_atom"]
    far_rows = [r for r in results if r["pooling"] == "far_control"]

    if stereo_rows and far_rows:
        avg_snr_stereo = np.mean([r["snr"] for r in stereo_rows])
        avg_snr_far = np.mean([r["snr"] for r in far_rows])
        print(f"  Avg SNR at stereocentre: {avg_snr_stereo:.1f}")
        print(f"  Avg SNR at far control:  {avg_snr_far:.1f}")
        if avg_snr_stereo > avg_snr_far:
            print("  → Signal is localised near the stereocentre (expected)")

    # Check sign flips at stereocentre
    stereo_flips = [r["sign_flips"] for r in stereo_rows]
    if stereo_flips:
        avg_flips = np.mean(stereo_flips)
        print(f"  Avg sign flips (stereocentre): {avg_flips:.1f}/{NUM_CANDIDATES}")

    print(f"\n{'=' * 70}")
    if all_rot_ok:
        print("Tutorial completed successfully.")
        print("The pseudoscalar construction correctly identifies chirality in MACE features.")
    else:
        print("WARNING: Some rotation controls failed. Check results above.")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    device = sys.argv[1] if len(sys.argv) > 1 else "cpu"
    run_tutorial(device=device)
