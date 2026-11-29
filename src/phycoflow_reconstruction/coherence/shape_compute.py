"""Lazy pooled fair persistence: new observer, distinct from per-pair v5."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping
from copy import deepcopy

import torch

from .families.topology.persistence import cubical_diagrams, sliced_diagram_distances
from .query_sampling import LINE_WEIGHTS, PAIR_SIGNS, index_pair, pair_index

VERSION = "round8_lazy_pooled_fair_shape_v1"
PAIRED_VERSION = "scalable_lazy_pooled_paired_shape_v1"
MIXTURE_VERSION = "ph_location_epoch_smoothstep_v1"
_SIGNS = ((1, 1), (-1, -1), (1, -1), (-1, 1))
_DIRECTIONS = (
    (1 / math.sqrt(2), 1 / math.sqrt(2)),
    (2 / math.sqrt(5), 1 / math.sqrt(5)),
    (1 / math.sqrt(5), 2 / math.sqrt(5)),
)
_OFFSETS = ((0.0, 0.0), (0.5, -0.5), (-0.5, 0.5))


def resolve_shape_mixture(declaration, *, step, steps_per_epoch):
    """Resolve the fixed Shape declaration at the pre-action accepted cursor.

    The returned coefficients contain no query, physical, or prefit weights.
    Recording this declaration and the accepted-action cursor is sufficient to
    reproduce the schedule across resume; this function consumes no RNG.
    """
    keys = {"version", "ph_coefficient", "location_coefficient", "ramp_epochs"}
    if not isinstance(declaration, Mapping) or set(declaration) != keys:
        raise ValueError("Shape mixture requires exactly version, coefficients and ramp_epochs")
    if declaration["version"] != MIXTURE_VERSION:
        raise ValueError("unknown Shape mixture version")
    values = []
    for name in ("ph_coefficient", "location_coefficient", "ramp_epochs"):
        value = declaration[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"Shape mixture {name} must be finite")
        value = float(value)
        if value < 0 or (name == "ramp_epochs" and value == 0):
            raise ValueError(f"invalid Shape mixture {name}")
        values.append(value)
    if type(step) is not int or step < 0 or type(steps_per_epoch) is not int or steps_per_epoch <= 0:
        raise ValueError("Shape mixture requires a nonnegative accepted step and positive epoch clock")
    ph, location, ramp_epochs = values
    epoch = step / steps_per_epoch
    progress = min(1.0, epoch / ramp_epochs)
    fraction = progress * progress * (3.0 - 2.0 * progress)
    return {
        "version": MIXTURE_VERSION,
        "ph_coefficient": ph,
        "location_coefficient": location,
        "effective_location_coefficient": location * fraction,
        "reporting_epoch": epoch,
        "ramp_fraction": fraction,
    }


def _mixture_coefficients(position, ph_coefficient, location_coefficient):
    """Return effective component weights, preserving absent-option behavior."""
    if ph_coefficient is None and location_coefficient is None:
        return (0.5, 0.5) if position is not None else (1.0, 0.0)
    if ph_coefficient is None or location_coefficient is None:
        raise ValueError("both explicit Shape coefficients are required")
    for name, value in (("ph", ph_coefficient), ("location", location_coefficient)):
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or value < 0):
            raise ValueError(f"Shape {name} coefficient must be nonnegative and finite")
    if position is None and location_coefficient != 0:
        raise ValueError("a location coefficient requires a fitted positional observer")
    return float(ph_coefficient), float(location_coefficient)


class LazyPooledShape:
    """Only selected field IDs are turned into filtrations; no pair bank.

    Fixed transform is provided from TRAIN. Calibrate with bounded TRAIN query
    batches using SOURCE/reference, then freeze positive pooled leaf scales.
    Counts record the number of calibration condition-query observations.
    """

    def __init__(
        self,
        field_mean,
        field_scale,
        *,
        dimensions=(0, 1),
        projections=32,
        periodic=False,
        floors=(1e-6, 1e-6),
    ):
        self.mean = torch.as_tensor(field_mean).detach().cpu().double().flatten()
        self.scale = torch.as_tensor(field_scale).detach().cpu().double().flatten()
        if (
            not self.mean.numel()
            or self.mean.shape != self.scale.shape
            or not torch.isfinite(self.mean).all()
            or not torch.isfinite(self.scale).all()
            or not (self.scale > 0).all()
        ):
            raise ValueError("positive finite TRAIN field transforms required")
        self.dimensions = tuple(dimensions)
        if (
            not self.dimensions
            or len(set(self.dimensions)) != len(self.dimensions)
            or any(type(d) is not int or d not in (0, 1) for d in self.dimensions)
            or isinstance(projections, bool)
            or not isinstance(projections, int)
            or projections < 2
        ):
            raise ValueError("invalid homology dimensions or projections")
        self.projections, self.periodic = int(projections), bool(periodic)
        self.floors = torch.as_tensor(floors, dtype=torch.float64)
        if (
            self.floors.shape != (2,)
            or not torch.isfinite(self.floors).all()
            or not (self.floors > 0).all()
        ):
            raise ValueError("positive finite category floors required")
        self.sums, self.counts, self.scales = {}, {}, None
        self.domain = None
        self.line_weights = list(LINE_WEIGHTS)
        self.provenance = None
        self.position = None
        self._position_geometry = None

    def set_position(self, state):
        """Opt into a separately TRAIN-fitted, fixed positional observation."""
        from .positional_shape import PositionalShape, _key

        position = PositionalShape(deepcopy(state))
        if self.domain is None or tuple(position.grid_shape) != tuple(self.domain[0]):
            raise ValueError("positional and pooled Shape domains differ")
        if self.domain[1] is None and not position.mask.all():
            raise ValueError("positional and pooled Shape masks differ")
        required = {_key(key) for key in self.scales}
        if not required.issubset(position.thresholds):
            raise ValueError("positional calibration lacks a Shape category")
        mask_digest = (None if self.domain[1] is None else hashlib.sha256(
            position.mask.numpy().tobytes()).hexdigest())
        if mask_digest != self.domain[1]:
            raise ValueError("positional and pooled Shape masks differ")
        self.position = position
        self._position_geometry = None

    def bind_position_geometry(self, family):
        """Check the fitted position map against the actual fixed family raster."""
        if self.position is None:
            return
        identity = family.geometry_sha256
        if not identity:
            raise ValueError("fitted Shape family geometry required")
        if self._position_geometry != identity:
            actual = family.grid_coordinates.detach().cpu().double()
            expected = torch.as_tensor(self.position.state["coordinates"]).double()
            if actual.shape != expected.shape or not torch.equal(actual, expected):
                raise ValueError("positional Shape and family raster coordinates differ")
            self._position_geometry = identity

    def _domain(self, x, mask):
        mask_digest = (
            None
            if mask is None
            else hashlib.sha256(mask.detach().cpu().numpy().tobytes()).hexdigest()
        )
        domain = (tuple(x.shape[-2:]), mask_digest, self.periodic)
        if self.domain is None:
            self.domain = domain
        elif self.domain != domain:
            raise ValueError("fixed Shape domain changed")
        return x.shape[-2] * x.shape[-1] if mask is None else int(mask.sum())

    def _queries(self, batch):
        n = self.mean.numel()
        for d in batch.self_queries:
            if d.index >= n:
                raise ValueError("invalid self query")
            for sign in (1, -1):
                yield ("self", sign, None), (d.index,), (sign,), None, d.weight / 2
        for d in batch.pair_queries:
            a, b = index_pair(n, d.index)
            for signs in _SIGNS:
                for line, weight in enumerate(self.line_weights):
                    yield ("mutual", signs, line), (a, b), signs, line, d.weight * weight / 4

    def _sampled_queries(self, batch):
        """One explicitly sampled sign/line per coalesced outer field ID."""
        n = self.mean.numel()
        for draw in batch.self_queries:
            if (
                not 0 <= draw.index < n
                or draw.inner_sign not in ((1,), (-1,))
                or draw.inner_line is not None
                or draw.inner_probability != 0.5
            ):
                raise ValueError("invalid sampled self Shape query")
            yield (
                ("self", draw.inner_sign[0], None),
                (draw.index,),
                draw.inner_sign,
                None,
                draw.weight,
            )
        for draw in batch.pair_queries:
            pair = index_pair(n, draw.index)
            line = draw.inner_line
            if (
                draw.inner_sign not in PAIR_SIGNS
                or isinstance(line, bool)
                or not isinstance(line, int)
                or not 0 <= line < len(LINE_WEIGHTS)
                or draw.inner_probability is None
                or not math.isclose(draw.inner_probability, LINE_WEIGHTS[line] / 4, rel_tol=1e-12)
            ):
                raise ValueError("invalid sampled mutual Shape query")
            yield ("mutual", draw.inner_sign, line), pair, draw.inner_sign, line, draw.weight

    def _filtration(self, x, ids, signs, line):
        indices = list(ids)
        y = (x[:, indices] - self.mean[indices].to(x)[None, :, None, None]) / self.scale[
            indices
        ].to(x)[None, :, None, None]
        if line is None:
            return signs[0] * y[:, 0]
        s = x.new_tensor(signs)[None, :, None, None]
        v = x.new_tensor(_DIRECTIONS[line])[None, :, None, None]
        off = x.new_tensor(_OFFSETS[line])[None, :, None, None]
        return ((y * s - off) / v).amax(1)

    def _filtration_bank(self, x, queries):
        """Construct selected scalar filtrations once, in batch/query order."""
        if not queries:
            raise ValueError("at least one selected Shape query is required")
        left = torch.tensor([q[1][0] for q in queries], device=x.device, dtype=torch.long)
        right = torch.tensor([q[1][-1] for q in queries], device=x.device, dtype=torch.long)
        mean, scale = self.mean.to(x), self.scale.to(x)

        def transformed(index):
            return (x.index_select(1, index) - mean[index][None, :, None, None]) / scale[index][
                None, :, None, None
            ]

        a, b = transformed(left), transformed(right)
        signs_left = x.new_tensor([q[2][0] for q in queries])[None, :, None, None]
        signs_right = x.new_tensor([q[2][-1] for q in queries])[None, :, None, None]
        lines = [0 if q[3] is None else q[3] for q in queries]
        directions = x.new_tensor([_DIRECTIONS[i] for i in lines])
        offsets = x.new_tensor([_OFFSETS[i] for i in lines])
        lhs = (a * signs_left - offsets[:, 0][None, :, None, None]) / directions[:, 0][
            None, :, None, None
        ]
        rhs = (b * signs_right - offsets[:, 1][None, :, None, None]) / directions[:, 1][
            None, :, None, None
        ]
        mutual = torch.tensor(
            [q[3] is not None for q in queries], device=x.device, dtype=torch.bool
        )[None, :, None, None]
        filtrations = torch.where(mutual, torch.maximum(lhs, rhs), a * signs_left)
        return filtrations

    def _diagram_bank(self, x, queries, mask, *, return_filtrations=False):
        """Construct selected diagrams, optionally sharing their filtration."""
        filtrations = self._filtration_bank(x, queries)
        flat = filtrations.permute(1, 0, 2, 3).reshape(-1, *x.shape[-2:])
        diagrams = cubical_diagrams(
            flat, periodic=self.periodic, dimensions=self.dimensions, valid_mask=mask
        )
        return (diagrams, filtrations) if return_filtrations else diagrams

    def _endpoint(self, x, queries, mask, *, include_position=True, position_grad=True):
        if self.position is None or not include_position:
            return self._diagram_bank(x, queries, mask), None
        diagrams, filtrations = self._diagram_bank(x, queries, mask, return_filtrations=True)
        if position_grad:
            features = self.position.features(filtrations, queries)
        else:
            with torch.no_grad():
                features = self.position.features(filtrations.detach(), queries)
        return diagrams, features

    def _distance(self, a, b, norm):
        left = [item[d] for item in a for d in self.dimensions]
        right = [item[d] for item in b for d in self.dimensions]
        finite = sliced_diagram_distances(
            left, right, projections=self.projections, essential_weight=0, normalization=norm
        )
        essential = torch.stack(
            [
                (x.essential.sort().values - y.essential.sort().values).abs().sum()
                for x, y in zip(left, right)
            ]
        )
        return torch.stack((finite, essential), -1).reshape(len(a), len(self.dimensions), 2)

    def _diagram(self, x, ids, signs, line, mask):
        return cubical_diagrams(
            self._filtration(x, ids, signs, line),
            periodic=self.periodic,
            dimensions=self.dimensions,
            valid_mask=mask,
        )

    @torch.no_grad()
    def accumulate(self, source, reference, batch, *, valid_mask=None):
        if self.scales is not None:
            raise ValueError("calibration already frozen")
        self._validate(source, reference)
        norm = self._domain(source, valid_mask)
        for d in (*batch.self_queries, *batch.pair_queries):
            if not math.isclose(d.probability, 1 / d.population, rel_tol=1e-12):
                raise ValueError("Shape calibration requires a fixed uniform query sample")
        queries = tuple(self._queries(batch))
        a = self._diagram_bank(source, queries, valid_mask)
        b = self._diagram_bank(reference, queries, valid_mask)
        raw = self._distance(a, b, norm).reshape(len(queries), len(source), len(self.dimensions), 2)
        if not torch.isfinite(raw).all():
            raise FloatingPointError("nonfinite calibration")
        sums = raw.double().sum(1).cpu()
        self_draws = {d.index: d for d in batch.self_queries}
        pair_draws = {d.index: d for d in batch.pair_queries}
        for row, (key, ids, _, _, _) in enumerate(queries):
            index = ids[0] if key[0] == "self" else pair_index(self.mean.numel(), *ids)
            multiplicity = (self_draws if key[0] == "self" else pair_draws)[index].count
            self.sums[key] = (
                self.sums.get(key, torch.zeros_like(sums[row])) + multiplicity * sums[row]
            )
            self.counts[key] = self.counts.get(key, 0) + multiplicity * len(source)

    def freeze(self, *, provenance):
        if self.scales is not None or not self.sums:
            raise ValueError("calibration missing or frozen")
        if not isinstance(provenance, dict):
            raise TypeError("TRAIN provenance required")
        ids, digest = (
            provenance.get("sample_ids", ()),
            provenance.get("source_checkpoint_sha256", ""),
        )
        if (
            provenance.get("split") != "train"
            or not ids
            or len(set(ids)) != len(ids)
            or not isinstance(digest, str)
            or len(digest) != 64
            or any(c not in "0123456789abcdef" for c in digest)
        ):
            raise ValueError("unique TRAIN IDs and SOURCE sha256 required")
        required = {("self", s, None) for s in (1, -1)}
        if self.mean.numel() > 1:
            required |= {("mutual", s, line) for s in _SIGNS for line in range(3)}
        if set(self.sums) != required:
            raise ValueError("all pooled sign/line categories require calibration")
        self.scales = {
            k: torch.maximum(v / self.counts[k], self.floors) for k, v in self.sums.items()
        }
        self.sums = {}
        self.provenance = dict(provenance)
        return self.state_dict()

    def _validate(self, x, y):
        if x.ndim != 4 or x.shape != y.shape or x.shape[1] != self.mean.numel():
            raise ValueError("Shape fields must align as [B,C,H,W]")

    def compile_queries(self, batches, *, exhaustive=False):
        """Merge a fixed pack, preserving its average and every multiplicity."""
        batches = tuple(batches)
        if not batches:
            raise ValueError("a nonempty fixed Shape query pack is required")
        merged = {}
        for batch in batches:
            queries = self._queries(batch) if exhaustive else self._sampled_queries(batch)
            for key, ids, signs, line, weight in queries:
                identity = (key, ids, signs, line)
                merged[identity] = merged.get(identity, 0.0) + weight / len(batches)
        return tuple((*identity, weight) for identity, weight in merged.items())

    def compile_reference(self, reference, queries, *, valid_mask=None):
        """Own detached immutable diagrams; the caller binds and checks identity."""
        if self.scales is None:
            raise ValueError("pooled TRAIN calibration must be frozen")
        self._validate(reference, reference)
        norm = self._domain(reference, valid_mask)
        with torch.no_grad():
            diagrams, features = self._endpoint(reference.detach(), queries, valid_mask)
        result = (diagrams, norm, tuple(reference.shape))
        return result if features is None else (*result, features)

    def score_compiled(self, members, queries, compiled_reference, *, valid_mask=None,
                       include_components=False, ph_coefficient=None, location_coefficient=None):
        """All-member fair score with one diagram construction per endpoint.

        No live feature is retained after this call. Only reference diagrams are
        reusable across optimizer updates. This kernel is differentiable in every
        supplied member and supports deterministic J1 and conditional J>=2.
        """
        target, norm, reference_shape, *position_target = compiled_reference
        if bool(position_target) != (self.position is not None):
            raise ValueError("compiled positional Shape target does not match observer")
        if members.ndim != 5 or tuple(members.shape[1:]) != reference_shape or not len(members):
            raise ValueError("Shape members must match compiled reference [J,B,C,H,W]")
        if self._domain(members[0], valid_mask) != norm:
            raise ValueError("compiled Shape domain changed")
        explicit = ph_coefficient is not None or location_coefficient is not None
        ph_weight, location_weight = _mixture_coefficients(
            self.position, ph_coefficient, location_coefficient
        )
        observe_position = self.position is not None and (location_weight != 0 or include_components)
        endpoints = [self._endpoint(x, queries, valid_mask, include_position=observe_position,
                                    position_grad=location_weight != 0)
                     for x in members]
        banks = [item[0] for item in endpoints]
        j = len(banks)
        attraction = sum(self._distance(x, target, norm) for x in banks) / j
        raw = attraction
        separation = torch.zeros_like(attraction)
        if j > 1:
            separation = sum(
                self._distance(banks[a], banks[b], norm)
                for a in range(j) for b in range(a + 1, j)
            ) / (j * (j - 1))
            raw = raw - separation
        raw = raw.reshape(len(queries), len(members[0]), len(self.dimensions), 2)
        scales = torch.stack([self.scales[q[0]] for q in queries]).to(raw)
        leaf = raw / scales[:, None]
        values = (0.9 * leaf[..., 0] + 0.1 * leaf[..., 1]).mean(-1)
        position_attraction = position_separation = None
        if observe_position:
            features = [item[1] for item in endpoints]
            position_attraction = sum(self.position.distance(x, position_target[0]) for x in features) / j
            position_separation = torch.zeros_like(position_attraction)
            if j > 1:
                position_separation = sum(
                    self.position.distance(features[a], features[b])
                    for a in range(j) for b in range(a + 1, j)
                ) / (j * (j - 1))
        if not explicit and self.position is not None:
            # Retain the historical compiled arithmetic when no declaration exists.
            values = 0.5 * (values + (position_attraction - position_separation) / self.position.unit)
        else:
            if ph_weight != 1:
                values = ph_weight * values
            if location_weight != 0:
                values = values + location_weight * (position_attraction - position_separation) / self.position.unit
        weights = values.new_tensor([q[4] for q in queries])
        result = {
            kind: sum(
                (values[i] * weights[i] for i, q in enumerate(queries) if q[0][0] == kind),
                start=values.new_zeros(len(members[0])),
            )
            for kind in ("self", "mutual")
        }
        if include_components:
            for label, part in (("attraction", attraction), ("separation", separation)):
                normalized = part.reshape(len(queries), len(members[0]), len(self.dimensions), 2) / scales[:, None]
                for kind in ("self", "mutual"):
                    for index, category, factor in ((0, "finite", 0.9), (1, "essential", 0.1)):
                        result[f"{kind}.{category}.{label}"] = sum(
                            (ph_weight * factor * normalized[i, ..., index].mean(-1) * weights[i]
                             for i, q in enumerate(queries) if q[0][0] == kind),
                            start=values.new_zeros(len(members[0])),
                        )
                        if explicit:
                            result[f"{kind}.raw.ph.{category}.{label}"] = sum(
                                (factor * normalized[i, ..., index].mean(-1) * weights[i]
                                 for i, q in enumerate(queries) if q[0][0] == kind),
                                start=values.new_zeros(len(members[0])),
                            ).detach()
            if observe_position:
                for label, part in (("attraction", position_attraction), ("separation", position_separation)):
                    for kind in ("self", "mutual"):
                        result[f"{kind}.position.{label}"] = sum(
                            (location_weight * part[i] / self.position.unit * weights[i]
                             for i, q in enumerate(queries) if q[0][0] == kind),
                            start=values.new_zeros(len(members[0])),
                        )
                        if explicit:
                            result[f"{kind}.raw.position.{label}"] = sum(
                                (part[i] * weights[i] for i, q in enumerate(queries)
                                 if q[0][0] == kind),
                                start=values.new_zeros(len(members[0])),
                            ).detach()
            if explicit:
                # The primary result stays differentiable; these records are telemetry.
                categories = ("finite", "essential", "position") if observe_position else ("finite", "essential")
                for kind in ("self", "mutual"):
                    for category in categories:
                        prefix = f"{kind}.{category}"
                        result[f"{prefix}.attraction"] = result[f"{prefix}.attraction"].detach()
                        result[f"{prefix}.separation"] = result[f"{prefix}.separation"].detach()
                        result[f"{prefix}.score"] = result[f"{prefix}.attraction"] - result[f"{prefix}.separation"]
                        raw_category = "position" if category == "position" else f"ph.{category}"
                        raw_prefix = f"{kind}.raw.{raw_category}"
                        result[f"{raw_prefix}.score"] = result[f"{raw_prefix}.attraction"] - result[f"{raw_prefix}.separation"]
        return result

    def score(
        self,
        first,
        second,
        reference,
        batch,
        *,
        valid_mask=None,
        return_leaves=False,
        exhaustive=False,
        mode="conditional",
        additional_members=(),
        empirical=False,
        return_components=False,
        capture_score_components=False,
        capture_unweighted_components=False,
        ph_coefficient=None,
        location_coefficient=None,
    ):
        if mode not in {"paired", "conditional"} or (mode == "paired") != (second is None):
            raise ValueError(
                "paired Shape requires one member; conditional Shape requires independent draws"
            )
        if self.scales is None:
            raise ValueError("pooled TRAIN calibration must be frozen")
        self._validate(first, reference)
        if second is not None:
            self._validate(second, reference)
        norm = self._domain(first, valid_mask)
        queries = tuple(self._queries(batch) if exhaustive else self._sampled_queries(batch))
        if additional_members and mode != "conditional":
            raise ValueError("additional Shape atoms require conditional mode")
        for member in additional_members:
            self._validate(member, reference)
        explicit = ph_coefficient is not None or location_coefficient is not None
        ph_weight, location_weight = _mixture_coefficients(
            self.position, ph_coefficient, location_coefficient
        )
        if capture_unweighted_components and self.position is None:
            raise ValueError("unweighted location capture requires a fitted positional observer")
        observe_position = self.position is not None and (
            location_weight != 0 or capture_score_components or capture_unweighted_components
            or return_components
        )
        atoms = (first,) if second is None else (first, second, *additional_members)
        endpoints = [self._endpoint(atom, queries, valid_mask, include_position=observe_position,
                                    position_grad=location_weight != 0 or capture_unweighted_components)
                     for atom in atoms]
        banks = [item[0] for item in endpoints]
        with torch.no_grad():
            t, target_features = self._endpoint(
                reference.detach(), queries, valid_mask, include_position=observe_position
            )
        shape = (len(queries), len(first), len(self.dimensions), 2)
        if mode == "conditional" and len(banks) == 2 and not empirical:
            # Retain the historical arithmetic order and its tie gradients.
            first_distance = self._distance(banks[0], t, norm)
            second_distance = self._distance(banks[1], t, norm)
            pair_distance = self._distance(banks[0], banks[1], norm)
            raw = (first_distance + second_distance - pair_distance) / 2
            if capture_score_components:
                attraction = (first_distance.detach() + second_distance.detach()) / 2
                separation = pair_distance.detach() / 2
        else:
            raw = sum(self._distance(bank, t, norm) for bank in banks) / len(banks)
            if capture_score_components:
                attraction = raw.detach()
            if mode == "conditional":
                count = len(banks)
                separation = sum(self._distance(banks[i], banks[j], norm)
                                 for i in range(count) for j in range(i + 1, count))
                raw = raw - separation / (count * (count if empirical else count - 1))
                if capture_score_components:
                    separation = separation.detach() / (count * (count if empirical else count - 1))
            elif capture_score_components:
                separation = torch.zeros_like(attraction)
        raw = raw.reshape(shape)
        scales = torch.stack([self.scales[q[0]] for q in queries]).to(raw)
        leaf = raw / scales[:, None]
        values = (0.9 * leaf[..., 0] + 0.1 * leaf[..., 1]).mean(-1)
        ph_values = values
        location = None
        if observe_position:
            features = [item[1] for item in endpoints]
            location = sum(self.position.distance(value, target_features) for value in features) / len(features)
            if capture_score_components:
                position_attraction = location.detach()
            if mode == "conditional":
                count = len(features)
                position_separation = sum(
                    self.position.distance(features[i], features[j])
                    for i in range(count) for j in range(i + 1, count)
                ) / (count * (count if empirical else count - 1))
                location = location - position_separation
                if capture_score_components:
                    position_separation = position_separation.detach()
            elif capture_score_components:
                position_separation = torch.zeros_like(position_attraction)
        component_values = {"ph": ph_values if ph_weight == 1 else ph_weight * ph_values}
        if observe_position:
            component_values["position"] = location_weight * location / self.position.unit
        if not explicit and self.position is not None:
            # Keep the historical operation order and tie gradients unchanged.
            values = component_values["ph"] + component_values["position"]
        else:
            values = component_values["ph"]
            if location_weight != 0:
                values = values + component_values["position"]
        weights = values.new_tensor([q[4] for q in queries])
        totals = {}
        for kind in ("self", "mutual"):
            indices = [i for i, q in enumerate(queries) if q[0][0] == kind]
            if indices:
                selection = torch.tensor(indices, device=values.device, dtype=torch.long)
                totals[kind] = (
                    values.index_select(0, selection) * weights.index_select(0, selection)[:, None]
                ).sum(0)
            else:
                totals[kind] = first.new_zeros(len(first))
        return_components = return_components or capture_score_components or capture_unweighted_components
        if not return_leaves and not return_components:
            return totals
        components = None
        if return_components:
            components = {
                f"{kind}.{label}": sum(
                    (part[i] * weights[i] for i, q in enumerate(queries) if q[0][0] == kind),
                    start=values.new_zeros(len(first)),
                )
                for label, part in component_values.items() for kind in ("self", "mutual")
            }
            if capture_score_components:
                for label, part in (("attraction", attraction), ("separation", separation),
                                    ("score", raw.detach())):
                    normalized = part.reshape(shape) / scales[:, None]
                    for kind in ("self", "mutual"):
                        for index, category, factor in ((0, "finite", 0.9), (1, "essential", 0.1)):
                            components[f"{kind}.ph.{category}.{label}"] = sum(
                                (ph_weight * factor * normalized[i, ..., index].mean(-1) * weights[i]
                                 for i, query in enumerate(queries) if query[0][0] == kind),
                                start=values.new_zeros(len(first)),
                            ).detach()
                            if explicit:
                                components[f"{kind}.raw.ph.{category}.{label}"] = sum(
                                    (factor * normalized[i, ..., index].mean(-1) * weights[i]
                                     for i, query in enumerate(queries) if query[0][0] == kind),
                                    start=values.new_zeros(len(first)),
                                ).detach()
                if observe_position:
                    for label, part in (("attraction", position_attraction),
                                        ("separation", position_separation),
                                        ("score", location.detach())):
                        for kind in ("self", "mutual"):
                            components[f"{kind}.position.{label}"] = sum(
                                (location_weight * part[i] / self.position.unit * weights[i]
                                 for i, query in enumerate(queries) if query[0][0] == kind),
                                start=values.new_zeros(len(first)),
                            ).detach()
                            if explicit:
                                components[f"{kind}.raw.position.{label}"] = sum(
                                    (part[i] * weights[i]
                                     for i, query in enumerate(queries) if query[0][0] == kind),
                                    start=values.new_zeros(len(first)),
                                ).detach()
            if capture_unweighted_components:
                for kind in ("self", "mutual"):
                    for label, part in (("ph", ph_values), ("position", location / self.position.unit)):
                        components[f"{kind}.unweighted.{label}"] = sum(
                            (part[i] * weights[i] for i, query in enumerate(queries)
                             if query[0][0] == kind),
                            start=values.new_zeros(len(first)),
                        )
        if not return_leaves:
            return totals, components
        leaves = {"self": {}, "pair": {}}
        for kind, draws in (("self", batch.self_queries), ("pair", batch.pair_queries)):
            for draw in draws:
                indices = [
                    i
                    for i, q in enumerate(queries)
                    if (q[0][0] == "self") == (kind == "self")
                    and (q[1][0] if kind == "self" else pair_index(self.mean.numel(), *q[1]))
                    == draw.index
                ]
                selection = torch.tensor(indices, device=values.device, dtype=torch.long)
                leaves[kind][draw.index] = (
                    values.index_select(0, selection)
                    * (weights.index_select(0, selection) / draw.weight)[:, None]
                ).sum(0)
        return (totals, leaves, components) if return_components else (totals, leaves)

    def state_dict(self):
        if self.scales is None:
            raise ValueError("calibration must be frozen")
        state = {
            "version": VERSION,
            "field_mean": self.mean.tolist(),
            "field_scale": self.scale.tolist(),
            "dimensions": self.dimensions,
            "projections": self.projections,
            "periodic": self.periodic,
            "floors": self.floors.tolist(),
            "domain": self.domain,
            "provenance": self.provenance,
            "scales": [(k, v.tolist(), self.counts[k]) for k, v in self.scales.items()],
        }
        if self.position is not None:
            state["position"] = deepcopy(self.position.state)
        return state

    @classmethod
    def from_state_dict(cls, state):
        required = {
            "version",
            "field_mean",
            "field_scale",
            "dimensions",
            "projections",
            "periodic",
            "floors",
            "domain",
            "provenance",
            "scales",
        }
        if (not isinstance(state, dict) or set(state) not in (required, required | {"position"})
                or state["version"] != VERSION):
            raise ValueError("incompatible Shape artifact")
        obj = cls(
            state["field_mean"],
            state["field_scale"],
            dimensions=state["dimensions"],
            projections=state["projections"],
            periodic=state["periodic"],
            floors=state["floors"],
        )

        def tuples(x):
            return tuple(tuples(y) for y in x) if isinstance(x, (list, tuple)) else x

        domain = tuples(state["domain"])
        if (
            not isinstance(domain, tuple)
            or len(domain) != 3
            or not isinstance(domain[0], tuple)
            or len(domain[0]) != 2
            or any(isinstance(n, bool) or not isinstance(n, int) or n < 2 for n in domain[0])
            or domain[2] != obj.periodic
            or (
                domain[1] is not None
                and (
                    not isinstance(domain[1], str)
                    or len(domain[1]) != 64
                    or any(c not in "0123456789abcdef" for c in domain[1])
                )
            )
        ):
            raise ValueError("invalid Shape domain")
        provenance = state["provenance"]
        if not isinstance(provenance, dict):
            raise TypeError("invalid Shape TRAIN provenance")
        ids, digest = (
            provenance.get("sample_ids", ()),
            provenance.get("source_checkpoint_sha256", ""),
        )
        if (
            provenance.get("split") != "train"
            or not isinstance(ids, (list, tuple))
            or not ids
            or any(not isinstance(x, str) or not x for x in ids)
            or len(set(ids)) != len(ids)
            or not isinstance(digest, str)
            or len(digest) != 64
            or any(c not in "0123456789abcdef" for c in digest)
        ):
            raise ValueError("invalid Shape TRAIN provenance")
        keys = {("self", sign, None) for sign in (1, -1)}
        if obj.mean.numel() > 1:
            keys |= {("mutual", signs, line) for signs in _SIGNS for line in range(3)}
        scales, counts = {}, {}
        try:
            for key, value, count in state["scales"]:
                key = tuples(key)
                scale = torch.as_tensor(value, dtype=torch.float64)
                if (
                    key in scales
                    or key not in keys
                    or scale.shape != (len(obj.dimensions), 2)
                    or not torch.isfinite(scale).all()
                    or (scale < obj.floors).any()
                    or isinstance(count, bool)
                    or not isinstance(count, int)
                    or count <= 0
                ):
                    raise ValueError("invalid Shape calibration scales")
                scales[key], counts[key] = scale, count
        except (TypeError, KeyError) as error:
            raise ValueError("invalid Shape calibration scales") from error
        if set(scales) != keys:
            raise ValueError("incomplete Shape calibration scales")
        obj.domain, obj.provenance, obj.scales, obj.counts = (
            domain,
            dict(provenance),
            scales,
            counts,
        )
        if "position" in state:
            obj.set_position(state["position"])
        return obj
