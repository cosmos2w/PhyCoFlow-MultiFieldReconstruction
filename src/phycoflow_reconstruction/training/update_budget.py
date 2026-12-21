"""Keep reporting epochs separate from the uninterrupted shuffled data stream."""

import math
from copy import deepcopy


def post_training_steps_per_epoch(config, dataset_length):
    optimization = config["optimization"]
    explicit = optimization.get("steps_per_epoch")
    if explicit is not None:
        if isinstance(explicit, bool) or not isinstance(explicit, int) or explicit < 1:
            raise ValueError("optimization.steps_per_epoch must be a positive integer")
        if optimization.get("sampling") != "full_pass":
            raise ValueError("explicit steps_per_epoch requires continuous full_pass sampling")
        return explicit
    return max(
        1,
        math.ceil(
            dataset_length
            * float(optimization.get("train_fraction", 1.0))
            / int(optimization["batch_size"])
        ),
    )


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


def sample_exposure(completed_steps, dataset_length, batch_size):
    """Count real samples, including a short final batch on each complete pass."""
    batches_per_pass = math.ceil(dataset_length / batch_size)
    complete, remainder = divmod(completed_steps, batches_per_pass)
    samples = complete * dataset_length + min(remainder * batch_size, dataset_length)
    return {
        "samples_seen": samples,
        "dataset_passes": samples / dataset_length,
        "batches_per_dataset_pass": batches_per_pass,
    }
