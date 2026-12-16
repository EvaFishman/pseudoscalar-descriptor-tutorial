# Pseudoscalar Descriptors from Equivariant Neural Network Features

Chirality-sensitive molecular descriptors built from the internal features of [MACE](https://github.com/ACEsuit/mace), an equivariant interatomic potential.

## What this does

Standard molecular descriptors (scalars) are identical for a molecule and its mirror image — they cannot distinguish R from S enantiomers. A **pseudoscalar** is rotation-invariant but flips sign under reflection, making it the minimal mathematical object that can encode chirality.

This repository extracts pseudoscalar descriptors from MACE's learned l=1 (vector) feature channels using Clebsch-Gordan contractions:

1. **Mix** 128 raw l=1 channels into candidate vector triples (a, b, c) via equivariant Linear
2. **Contract** (a, b) → pseudovector via l=1(odd) × l=1(odd) → l=1(even) [cross-product-like]
3. **Contract** pseudovector with c → pseudoscalar via l=1(even) × l=1(odd) → l=0(odd)

This is the equivariant generalisation of the classical scalar triple product **a · (b × c)**.

## Key results

- **Sign flip**: All 16 pseudoscalar candidates flip sign between R and S enantiomers
- **Rotation invariance**: Values unchanged under any proper rotation (verified numerically)
- **Signal localisation**: Signal-to-noise ratio is consistently higher at the stereocentre than at topologically distant atoms — the descriptor "knows where chirality lives"

## Files

| File | Description |
|---|---|
| `pseudoscalar_extractor.py` | Core `PseudoscalarExtractor` class |
| `mace_features.py` | MACE feature extraction + pooling utilities |
| `validation.py` | Three-level validation suite (synthetic → classical → MACE) |
| `tutorial.py` | End-to-end demo on public chiral molecules |

## Quick start

```bash
pip install -r requirements.txt
python tutorial.py        # full demo (CPU, ~2 min)
python tutorial.py cuda   # with GPU
python validation.py      # run all validation checks
```

## Molecules used

All molecules are publicly available and generated from SMILES via RDKit:

- (R)-alanine — simplest chiral amino acid
- (S)-ibuprofen — common NSAID
- (R)-limonene — chiral terpene
- (S)-naproxen — anti-inflammatory

No proprietary datasets are required.

## Dependencies

- [MACE](https://github.com/ACEsuit/mace) (pretrained MACE-OFF23 model, downloaded automatically)
- [e3nn](https://github.com/e3nn/e3nn) (equivariant neural network framework)
- [RDKit](https://www.rdkit.org/) (cheminformatics)
- [ASE](https://wiki.fysik.dtu.dk/ase/) (atomic simulation environment)
- PyTorch, NumPy

## How it works (Feynman-style)

A molecule's mirror image has the same bond lengths, angles, and atom types. Any descriptor that only looks at those things gives the same number for both — it's "blind" to handedness.

But three vectors that don't all lie in one plane define a handedness: take the dot product of one with the cross product of the other two (the "scalar triple product"). Flip the molecule in a mirror and that number flips sign. Rotate the molecule and it stays the same. That's a pseudoscalar.

MACE, being an equivariant network, learns 128 vector-valued features per atom. We mix those down into groups of three and apply the same triple-product idea (via Clebsch-Gordan coefficients, which are the spherical-harmonic generalisation). The result is a set of numbers that are guaranteed by the mathematics of the construction to flip sign under reflection and stay put under rotation — exactly what you need to tell R from S.

## Applications & transfer learning

The pseudoscalar descriptors extracted here are ready-made features for any downstream ML task where chirality matters. `tutorial.py` saves a `pseudoscalar_descriptors.csv` with 16 pseudoscalar values per molecule per MACE layer, pooled at the stereocentre. These can be used directly as input features:

- **Enantioselectivity prediction** — correlate pseudoscalar descriptors with experimental enantiomeric excess (%ee) or ΔΔG‡ across a reaction library. Because the descriptors are chirality-aware by construction, they capture information that conventional l=0 scalar features miss entirely.
- **Chiral property regression** — optical rotation, circular dichroism, or any property that changes sign between enantiomers. Standard QSAR descriptors are symmetric and cannot model these without manual feature engineering.
- **Transfer learning from pretrained potentials** — MACE-OFF23 was trained on conformational energies, not chirality tasks. The fact that its learned l=1 features already encode meaningful chiral information suggests that equivariant potentials learn richer representations than their training objective requires. Extracting pseudoscalars is a lightweight way to repurpose these representations for new tasks without retraining.
- **Catalyst or ligand screening** — rank candidate catalysts by their predicted enantioselectivity using pseudoscalar descriptors as the feature space for a simple regression model.

The key idea is that the pseudoscalar construction is a **general-purpose adapter**: it converts any equivariant model's vector features into chirality-sensitive descriptors, enabling transfer learning to chiral-aware tasks from models that were never explicitly trained on chirality.

## License

MIT
