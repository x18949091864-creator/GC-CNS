"""Metadata and compatibility rules for new public checkpoint files."""
import math
from collections.abc import Mapping


SCHEMA = "gc-cns-checkpoint-v3"
ROLES = {"initial", "recovery", "best", "last"}


def tag(payload, role):
    if role not in ROLES:
        raise ValueError("Unknown checkpoint role")
    return {**payload, "checkpoint_schema": SCHEMA, "checkpoint_role": role}


def require_role(payload, role):
    if payload.get("checkpoint_schema") != SCHEMA or payload.get("checkpoint_role") != role:
        raise ValueError(f"Expected a V3 {role} checkpoint")


def check_recovery(payload, identity):
    require_role(payload, "recovery")
    if payload.get("identity") != identity:
        raise ValueError("Recovery identity mismatch (recipe, train/validation cache, initial, device or sampler)")


def check_inference(payload, recipe, role, *, archived=False):
    """Prove the new role, or require an independently attested legacy role."""
    if not isinstance(payload, Mapping):
        raise ValueError("Checkpoint must be a mapping")
    identity = payload.get("identity")
    if isinstance(identity, Mapping) and "recipe" in identity and identity["recipe"] != recipe.identity():
        raise ValueError("Public checkpoint identity differs from selected experiment")
    schema = payload.get("checkpoint_schema")
    if schema is None:
        if not archived:
            raise ValueError("Legacy checkpoint role needs an archived SHA256 or explicit legacy attestation")
        if "checkpoint_role" in payload and payload["checkpoint_role"] != role:
            raise ValueError("Legacy checkpoint role disagrees with the requested role")
        return
    require_role(payload, role)
    if not isinstance(identity, Mapping) or identity.get("recipe") != recipe.identity():
        raise ValueError("V3 checkpoint recipe is missing or differs")
    if not all(identity.get("caches", {}).get(split, {}).get("manifest_sha256")
               for split in ("train", "validation")):
        raise ValueError("V3 checkpoint is missing train or validation cache lineage")
    epoch = payload.get("epoch")
    if (type(epoch) is not int or not 1 <= epoch <= recipe.epochs
            or (role == "last" and epoch != recipe.epochs)):
        raise ValueError("Checkpoint epoch is invalid for the requested role")
    if not math.isfinite(payload.get("validation_mae", math.nan)):
        raise ValueError("Checkpoint validation MAE is missing or nonfinite")
    if role == "best" and payload.get("selection_rule") != "earliest_minimum_validation_mae":
        raise ValueError("Best checkpoint selection metadata is missing")
