"""Resolve post-training reporting epochs and their frame exposure."""

import math
from copy import deepcopy


def post_training_steps_per_epoch(config, dataset_length=None):
    optimization = config["optimization"]
    sampling = optimization.get("sampling")
    explicit = optimization.get("steps_per_epoch")
    if explicit is not None:
        if isinstance(explicit, bool) or not isinstance(explicit, int) or explicit < 1:
            raise ValueError("optimization.steps_per_epoch must be a positive integer")
        if sampling not in {"full_pass", "random_epoch_subset"}:
            raise ValueError("explicit steps_per_epoch requires full_pass or random_epoch_subset sampling")
        return explicit
    if sampling == "random_epoch_subset":
        raise ValueError("random_epoch_subset requires explicit optimization.steps_per_epoch")
    return max(
        1,
        math.ceil(
            dataset_length
            * float(optimization.get("train_fraction", 1.0))
            / int(optimization["batch_size"])
        ),
    )


def random_epoch_batch_sizes(config, dataset_length):
    """Balance a freshly sampled TRAIN subset over nonempty, capped batches."""
    optimization = config["optimization"]
    if optimization.get("sampling") != "random_epoch_subset":
        return None
    fraction = float(optimization.get("train_fraction", 1.0))
    if not 0 < fraction <= 1:
        raise ValueError("optimization.train_fraction must lie in (0,1]")
    steps = post_training_steps_per_epoch(config, dataset_length)
    samples = math.ceil(dataset_length * fraction)
    batch_size = int(optimization["batch_size"])
    if not steps <= samples <= steps * batch_size:
        raise ValueError(
            f"random_epoch_subset cannot distribute {samples} TRAIN frames over "
            f"{steps} nonempty batches capped at {batch_size}"
        )
    size, remainder = divmod(samples, steps)
    return tuple(size + (index < remainder) for index in range(steps))


def resolve_external_policy_settings(config, dataset_length=None, *, steps_per_epoch=None):
    """Bind the PI update clock without changing the user configuration.

    A fresh trainer derives the clock from its dataset and optimization settings.
    A checkpoint transition can supply its verified reporting clock directly.
    An explicit PI clock must agree with the resolved clock in both cases.
    """
    settings = config["optimization"].get("multitask", {}).get("external_policy")
    if settings is None:
        return None
    settings = deepcopy(settings)
    pi = settings.get("lagrangian", {}).get("epoch_calibrated_pi")
    if pi is not None:
        resolved = steps_per_epoch
        if resolved is None:
            resolved = post_training_steps_per_epoch(config, dataset_length)
        if type(resolved) is not int or resolved < 1:
            raise ValueError("resolved reporting clock must be a positive integer")
        if pi.get("steps_per_epoch", resolved) != resolved:
            raise ValueError("epoch_calibrated_pi steps_per_epoch differs from resolved reporting clock")
        pi["steps_per_epoch"] = resolved
    return settings


def sample_exposure(completed_steps, dataset_length, batch_size, *, epoch_batch_sizes=None):
    """Count real sample visits, including partial batches and reporting epochs."""
    if epoch_batch_sizes is not None:
        complete, remainder = divmod(completed_steps, len(epoch_batch_sizes))
        samples_per_epoch = sum(epoch_batch_sizes)
        samples = complete * samples_per_epoch + sum(epoch_batch_sizes[:remainder])
        return {
            "samples_seen": samples,
            "dataset_passes": samples / dataset_length,
            "samples_per_reporting_epoch": samples_per_epoch,
        }
    batches_per_pass = math.ceil(dataset_length / batch_size)
    complete, remainder = divmod(completed_steps, batches_per_pass)
    samples = complete * dataset_length + min(remainder * batch_size, dataset_length)
    return {
        "samples_seen": samples,
        "dataset_passes": samples / dataset_length,
        "batches_per_dataset_pass": batches_per_pass,
    }
