"""Compare SOURCE gradients at two localities without changing the training objective."""

import math

import torch

from .internal_calibration import sample_weighted_parameter_gradients


def compare_increment_gradients(batches, parameters, *, split):
    """Compare on matched TRAIN graphs without an optimizer update.

    Each batch is (condition IDs, global scores, resolved scores). Use the
    two per-condition score vectors computed on the same member maps. Each optimizer batch contributes
    one gradient pair, including a short last batch, as in the collaborator's
    fit_spatial_scale.py at b4778722. Keep the receipt with the SOURCE identity.
    """
    if split != "train":
        raise ValueError("gradient calibration requires TRAIN")
    parameters = tuple(parameters)
    rows = []
    seen = set()
    for ids, baseline, resolved in batches:
        result = {"global": baseline, "position": resolved}
        ids = list(ids)
        if seen.intersection(ids) or any(
            result[key].shape != (len(ids),) for key in ("global", "position")
        ):
            raise ValueError("expected unique TRAIN IDs and aligned per-condition scores")
        seen.update(ids)
        losses = {key: result[key].mean() for key in ("global", "position")}
        gradients, _, _ = sample_weighted_parameter_gradients([(ids, losses)], parameters)
        # Real inner product on the optimizer's real and imaginary coordinates.
        moments = torch.zeros(3, dtype=torch.float64, device=parameters[0].device)
        for left, right in zip(gradients["global"], gradients["position"], strict=True):
            if left.is_complex():
                left, right = torch.view_as_real(left), torch.view_as_real(right)
            g, h = left.double(), right.double()
            moments += torch.stack((g.square().sum(), h.square().sum(), (g * h).sum()))
        a, d, u = moments.tolist()
        rows.append({"sample_ids": ids, "global_squared": a, "position_squared": d, "cross": u})
        del gradients, losses, result, baseline, resolved
    if not rows:
        raise ValueError("gradient comparison requires nonempty TRAIN batches")
    a, d, u = (
        math.fsum(row[k] for row in rows) / len(rows)
        for k in ("global_squared", "position_squared", "cross")
    )
    if not all(map(math.isfinite, (a, d, u))) or min(a, d) <= 0:
        raise ValueError("nonfinite or disconnected Scale gradients")
    return {
        "split": split,
        "rms_ratio": math.sqrt(d / a),
        "cosine": u / math.sqrt(a * d),
        "rms_matching_gain": math.sqrt(a / d),
        "batches": rows,
    }
