"""
Pseudoscalar descriptor extraction from equivariant neural network features.

Builds candidate pseudoscalar values from l=1 (vector) feature channels of an
equivariant interatomic potential, using Clebsch-Gordan contractions. A
pseudoscalar is rotation-invariant but sign-flipping under reflection -- the
minimal mathematical object that can distinguish a molecule from its mirror
image (R from S).

The construction:
  1. Mix N raw l=1 channels down to candidate vector triples (a, b, c) via
     an equivariant Linear layer.
  2. Contract (a, b) via l=1(odd) x l=1(odd) -> l=1(even): the cross-product-
     like, antisymmetric coupling (a pseudovector).
  3. Contract that pseudovector with c via l=1(even) x l=1(odd) -> l=0(odd):
     the final pseudoscalar.

This is the equivariant generalisation of the classical scalar triple product
a . (b x c). Fixed random weights (seeded, not trained) are used because there
is no training signal -- the point is to probe whether the network's frozen
features contain chirality information at all. Any valid CG path to "0o" is
guaranteed by e3nn's parity bookkeeping to behave as a pseudoscalar.
"""

import os

os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

import numpy as np
import torch
from e3nn import o3


class PseudoscalarExtractor:
    """
    Builds `num_candidates` independent pseudoscalar values from l=1 feature
    channels, using a fixed (seeded, not trained) equivariant Linear mixing +
    two-step Clebsch-Gordan contraction.

    Construct once with a given seed, then call on every molecule's l=1
    features. The SAME extractor instance (same weights) must be used for
    all molecules being compared.

    Args:
        num_input_channels: Number of l=1 feature channels (e.g. 128 for
            MACE-OFF23 medium).
        num_candidates: How many independent pseudoscalar probes to build.
        seed: RNG seed for the mixing weights. Fixed for reproducibility.
    """

    def __init__(self, num_input_channels: int, num_candidates: int = 16, seed: int = 0):
        self.num_input_channels = num_input_channels
        self.num_candidates = num_candidates

        irreps_in = o3.Irreps(f"{num_input_channels}x1o")
        irreps_mixed = o3.Irreps(f"{3 * num_candidates}x1o")

        # Seed only this module's construction, then restore global RNG state.
        prev_rng_state = torch.random.get_rng_state()
        torch.manual_seed(seed)
        self.lin = o3.Linear(irreps_in, irreps_mixed)
        torch.random.set_rng_state(prev_rng_state)

        for p in self.lin.parameters():
            p.requires_grad_(False)

        n = num_candidates
        # has_weight=False: avoid extra per-candidate scalars seeded from
        # ambient RNG state. CG coefficients alone are a complete pseudoscalar.
        self.cross_tp = o3.TensorProduct(
            f"{n}x1o", f"{n}x1o", f"{n}x1e",
            instructions=[(0, 0, 0, "uuu", False)],
        )
        self.triple_tp = o3.TensorProduct(
            f"{n}x1e", f"{n}x1o", f"{n}x0o",
            instructions=[(0, 0, 0, "uuu", False)],
        )

    def __call__(self, higher_order_l1: np.ndarray) -> np.ndarray:
        """
        Compute pseudoscalar candidates from l=1 features.

        Args:
            higher_order_l1: Shape (num_input_channels, 3), the l=1 slice
                of a pooled feature vector.

        Returns:
            Shape (num_candidates,) array of pseudoscalar values.
        """
        if higher_order_l1.shape != (self.num_input_channels, 3):
            raise ValueError(
                f"Expected shape ({self.num_input_channels}, 3), "
                f"got {higher_order_l1.shape}."
            )

        x = torch.tensor(higher_order_l1, dtype=torch.get_default_dtype())
        with torch.no_grad():
            mixed = self.lin(x.reshape(-1)).reshape(3 * self.num_candidates, 3)
            a = mixed[: self.num_candidates]
            b = mixed[self.num_candidates : 2 * self.num_candidates]
            c = mixed[2 * self.num_candidates :]
            cross = self.cross_tp(a.reshape(-1), b.reshape(-1))
            pseudo = self.triple_tp(cross, c.reshape(-1))

        return pseudo.numpy()


if __name__ == "__main__":
    print("Validating PseudoscalarExtractor on synthetic data\n")

    extractor = PseudoscalarExtractor(num_input_channels=8, num_candidates=5, seed=0)

    rng = np.random.default_rng(1)
    x = rng.normal(size=(8, 3))

    pseudo = extractor(x)
    print(f"Pseudoscalar values: {pseudo}")

    # Reflection: negate one axis (improper transform, det = -1).
    # Every candidate must flip sign exactly.
    x_reflected = x * np.array([-1.0, 1.0, 1.0])
    pseudo_reflected = extractor(x_reflected)
    reflection_error = float(np.max(np.abs(pseudo + pseudo_reflected)))
    print(f"Reflection check: max |p + p_reflected| = {reflection_error:.2e} (expect ~0)")

    # Rotation: apply a random proper rotation (det = +1).
    # Every candidate must be unchanged.
    rotation_matrix = o3.rand_matrix(1)[0].numpy()
    x_rotated = x @ rotation_matrix.T
    pseudo_rotated = extractor(x_rotated)
    rotation_error = float(np.max(np.abs(pseudo - pseudo_rotated)))
    print(f"Rotation check:   max |p - p_rotated|   = {rotation_error:.2e} (expect ~0)")

    if reflection_error > 1e-5 or rotation_error > 1e-5:
        raise RuntimeError("Validation FAILED. Do not trust this module.")

    print("\n[PASS] Rotation-invariant and reflection-odd confirmed.")
