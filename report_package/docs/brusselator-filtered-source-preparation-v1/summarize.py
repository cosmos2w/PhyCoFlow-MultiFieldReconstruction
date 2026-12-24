"""Diagnostic RMS activity and combination geometry; no method selection."""

import itertools
import math

import numpy as np

NAMES = ("MSE", "Data", "PDE", "A", "B", "C")
FAMILIES = ("A", "B", "C")


def summarize_rows(rows):
    expected = {
        (seed, flag) for seed in (700000, 700001, 700002) for flag in (False, True)
    }
    if len(rows) != 6 or {(r["batch_seed"], r["filtered"]) for r in rows} != expected:
        raise ValueError("require all six paired gradient rows")
    for row in rows:
        if type(row["filtered"]) is not bool or any(
            set(row[key]) != set(NAMES) for key in ("norms", "raw_losses", "cosines")
        ):
            raise ValueError("objective coverage changed")
        norms, cosines = row["norms"], row["cosines"]
        if (
            any(
                not math.isfinite(v) or v < 0
                for v in (*norms.values(), *row["raw_losses"].values())
            )
            or norms["Data"] <= 1e-12
        ):
            raise ValueError("invalid losses or gradient norms")
        for a in NAMES:
            if set(cosines[a]) != set(NAMES):
                raise ValueError("incomplete cosine matrix")
            for b in NAMES:
                value = cosines[a][b]
                if (value is None) != (norms[a] * norms[b] <= 1e-24):
                    raise ValueError("zero-gradient availability changed")
                if value is not None and (
                    not math.isfinite(value)
                    or abs(value) > 1 + 1e-12
                    or cosines[b][a] is None
                    or abs(value - cosines[b][a]) > 1e-12
                ):
                    raise ValueError("invalid or asymmetric cosine matrix")
        active = [name for name in NAMES if norms[name] > 1e-12]
        matrix = np.array([[cosines[a][b] for b in active] for a in active])
        if (
            not np.allclose(np.diag(matrix), 1, atol=1e-12, rtol=0)
            or np.linalg.eigvalsh(matrix).min() < -1e-10
        ):
            raise ValueError("cosines do not describe a valid gradient Gram matrix")
    result = {"combinations": []}
    for filtered, label in ((False, "raw"), (True, "filtered")):
        selected = [row for row in rows if row["filtered"] is filtered]
        rms = {
            name: math.sqrt(
                math.fsum(row["norms"][name] ** 2 for row in selected) / len(selected)
            )
            for name in NAMES
        }
        inactive = [name for name in NAMES if rms[name] <= 1e-12]
        scales = {
            name: min(1e12, max(1e-12, rms["Data"] / rms[name]))
            for name in FAMILIES
            if name not in inactive
        }
        result[label] = {
            "rms_norms": rms,
            "inactive_objectives": inactive,
            "diagnostic_scales": scales,
        }
        for row in selected:
            norms, cosines = row["norms"], row["cosines"]

            def dot(left, right, norms=norms, cosines=cosines):
                if norms[left] == 0 or norms[right] == 0:
                    return 0.0
                value = cosines[left][right]
                return None if value is None else value * norms[left] * norms[right]

            for size in (1, 2, 3):
                for group in itertools.combinations(FAMILIES, size):
                    record = {
                        "variant": label,
                        "batch_seed": row["batch_seed"],
                        "combination": "+".join(group),
                    }
                    if any(name not in scales for name in group):
                        record.update(available=False, reason="RMS-inactive family")
                    elif any(
                        dot(a, b) is None
                        for a in group
                        for b in (*group, "MSE", "Data", "PDE")
                    ):
                        record.update(
                            available=False, reason="unresolved small-gradient product"
                        )
                    else:
                        terms = [
                            scales[a] * scales[b] * dot(a, b) / size**2
                            for a in group
                            for b in group
                        ]
                        norm = math.sqrt(max(0.0, math.fsum(terms)))
                        separate = (
                            math.fsum(scales[name] * norms[name] for name in group)
                            / size
                        )
                        directions = {
                            name: None
                            if norm * norms[name] <= 1e-24
                            else math.fsum(scales[a] * dot(a, name) for a in group)
                            / (size * norm * norms[name])
                            for name in ("MSE", "Data", "PDE")
                        }
                        record.update(
                            available=True,
                            norm=norm,
                            cancellation_ratio=None
                            if separate <= 1e-12
                            else norm / separate,
                            cosines=directions,
                        )
                    result["combinations"].append(record)
    return result
