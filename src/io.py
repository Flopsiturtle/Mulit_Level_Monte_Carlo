import hashlib
import json
import re
from pathlib import Path

import h5py
import numpy as np
import pyerrors as pe

from src.paths import DATA_DIR, RESULTS_2PT_DIR, RESULTS_3PT_DIR, RESULTS_DIR

_EMT_PREFACTOR = 20**3 * 6.08 / 192
CATALOG_PATH = RESULTS_DIR / "catalog.json"

# Default values assumed when older saved files do not record a newer field
METADATA_DEFAULTS = {}
OPERATOR_DEFAULTS = {
    "component": "re",
    "vev_sub": False,
    "prefactor": 1.0,
}


# =============================================================================
# HDF5 Loaders
# =============================================================================


def load_dt1p9(path=None):
    """Load operators from unified_data_dt1p9.h5 into a dict."""
    h5_path = Path(path) if path is not None else DATA_DIR / "unified_data_dt1p9.h5"

    with h5py.File(h5_path, "r") as f:
        A1pp3 = f["Glueballs/momentum_0_0_0/iteration_3/shape_0/A1_P+"][:, :, :, :, 0]
        A1pp1 = f["Glueballs/momentum_0_0_0/iteration_1/shape_0/A1_P+"][:, :, :, :, 0]
        A1pp2 = f["Glueballs/momentum_0_0_0/iteration_2/shape_0/A1_P+"][:, :, :, :, 0]

        EMT0 = _EMT_PREFACTOR * f["EMT/momentum_0_0_0/iteration_0/representation_0"][:, :, :, :, 0]
        EMT1 = _EMT_PREFACTOR * f["EMT/momentum_0_0_0/iteration_0/representation_1"][:, :, :, :, 0]
        EMT2 = _EMT_PREFACTOR * f["EMT/momentum_0_0_0/iteration_0/representation_2"][:, :, :, :, 0]

    return {
        "A1pp3_dt1p9": A1pp3,
        "A1pp1_dt1p9": A1pp1,
        "A1pp2_dt1p9": A1pp2,
        "EMT0_dt1p9": EMT0,
        "EMT1_dt1p9": EMT1,
        "EMT2_dt1p9": EMT2,
        "EMT0_dt1p9_vev": EMT0 - np.mean(EMT0, axis=(0, 1, 2)),
        "EMT1_dt1p9_vev": EMT1 - np.mean(EMT1, axis=(0, 1, 2)),
        "EMT2_dt1p9_vev": EMT2 - np.mean(EMT2, axis=(0, 1, 2)),
        "A1pp3_dt1p9_vev": A1pp3 - np.mean(A1pp3, axis=(0, 1, 2)),
    }


def load_dt1p19(path=None):
    """Load operators from unified_data_cc0_1-200_301-350_dt1p19_dt1p4_mom.h5 into a dict."""
    h5_path = (
        Path(path)
        if path is not None
        else DATA_DIR / "unified_data_cc0_1-200_301-350_dt1p19_dt1p4_mom.h5"
    )

    with h5py.File(h5_path, "r") as f:
        A1pp3_p0 = f["Glueballs/momentum_0_0_0/iteration_3/shape_0/A1_P+"][:, :, :, :, 0]
        A1pp3_p1 = f["Glueballs/momentum_0_0_1/iteration_3/shape_0/A1_4"][:, :, :, :, 0]

        EMT0_p0 = -_EMT_PREFACTOR * f["EMT/momentum_0_0_0/iteration_0/representation_0"][:, :, :, :, 0]
        EMT2_p0 = -_EMT_PREFACTOR * f["EMT/momentum_0_0_0/iteration_0/representation_2"][:, :, :, :, 0]
        EMT0_p1 = -_EMT_PREFACTOR * f["EMT/momentum_0_0_1/iteration_0/representation_0"][:, :, :, :, 0]
        EMT2_p1 = -_EMT_PREFACTOR * f["EMT/momentum_0_0_1/iteration_0/representation_2"][:, :, :, :, 0]

    return {
        "A1pp3_dt1p19_p0": A1pp3_p0,
        "A1pp3_dt1p19_p1": A1pp3_p1,
        "EMT0_dt1p19_p0": EMT0_p0,
        "EMT2_dt1p19_p0": EMT2_p0,
        "EMT0_dt1p19_p1": EMT0_p1,
        "EMT2_dt1p19_p1": EMT2_p1,
        "EMT0_dt1p19_p0_vev": EMT0_p0 - np.mean(EMT0_p0, axis=(0, 1, 2)),
        "EMT2_dt1p19_p0_vev": EMT2_p0 - np.mean(EMT2_p0, axis=(0, 1, 2)),
        "A1pp3_dt1p19_p0_vev": A1pp3_p0 - np.mean(A1pp3_p0, axis=(0, 1, 2)),
    }


def check_h5_data(path, dataset=None, verbose=True):
    """Inspect numeric datasets in an HDF5 file for NaNs, infinities, exact zeros, and ranges."""
    h5_path = Path(path)
    report = {}

    # Collect either the requested dataset or every dataset stored in the file
    with h5py.File(h5_path, "r") as f:
        targets = []
        if dataset is not None:
            targets.append((dataset, f[dataset]))
        else:
            f.visititems(
                lambda name, obj: targets.append((name, obj))
                if isinstance(obj, h5py.Dataset)
                else None
            )

        # Compute validity counts and value ranges for each numeric dataset
        for name, dset in targets:
            arr = dset[...]
            if not np.issubdtype(arr.dtype, np.number):
                continue

            is_float = np.issubdtype(arr.dtype, np.floating)
            n_nan = int(np.isnan(arr).sum()) if is_float else 0
            n_inf = int(np.isinf(arr).sum()) if is_float else 0
            n_zero = int(np.count_nonzero(arr == 0))

            finite = arr[np.isfinite(arr)] if is_float else arr
            summary = {
                "shape": arr.shape,
                "dtype": str(arr.dtype),
                "n_nan": n_nan,
                "n_inf": n_inf,
                "n_zero": n_zero,
                "min": float(np.min(finite)) if finite.size else np.nan,
                "max": float(np.max(finite)) if finite.size else np.nan,
                "mean": float(np.mean(finite)) if finite.size else np.nan,
            }
            report[name] = summary

            if verbose:
                status = "OK" if (n_nan == 0 and n_inf == 0 and n_zero == 0) else "CHECK"
                print(
                    f"[{status}] {name} {summary['shape']}: "
                    f"nan={n_nan}, inf={n_inf}, zero={n_zero}, "
                    f"min={summary['min']:.3e}, max={summary['max']:.3e}, mean={summary['mean']:.3e}"
                )

    return report


# =============================================================================
# pyerrors JSON Serialization Helpers
# =============================================================================


def _encode_key(key):
    if isinstance(key, str):
        return ["str", key]
    if isinstance(key, (int, np.integer)):
        return ["int", int(key)]
    if isinstance(key, tuple):
        return ["tuple", [_encode_key(k) for k in key]]
    raise TypeError(f"Unsupported dict key type for JSON caching: {type(key)}")


def _decode_key(encoded):
    kind, val = encoded
    if kind == "str":
        return val
    if kind == "int":
        return int(val)
    if kind == "tuple":
        return tuple(_decode_key(k) for k in val)
    raise ValueError(f"Unknown encoded key kind: {kind}")


def _flatten_dict(d, obs_list):
    """Replace leaf Obs structures in a (possibly nested) dict with indices into obs_list."""
    entries = []
    for k, v in d.items():
        if isinstance(v, dict):
            entries.append([_encode_key(k), "dict", _flatten_dict(v, obs_list)])
        else:
            idx = len(obs_list)
            obs_list.append(v)
            entries.append([_encode_key(k), "leaf", idx])
    return entries


def _unflatten_dict(entries, obs_list):
    result = {}
    for enc_key, kind, payload in entries:
        key = _decode_key(enc_key)
        if kind == "dict":
            result[key] = _unflatten_dict(payload, obs_list)
        else:
            result[key] = obs_list[payload]
    return result


def save_obs_json(obj, path, description="", gz=True):
    """Save a pyerrors Obs, Corr, list/array of Obs, or (nested) dict of them to .json(.gz)."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if isinstance(obj, dict):
        obs_list = []
        structure = _flatten_dict(obj, obs_list)
        meta = json.dumps({"__dict_structure__": structure, "description": description})
        pe.input.json.dump_to_json(obs_list, str(out_path), description=meta, gz=gz)
    else:
        pe.input.json.dump_to_json(obj, str(out_path), description=description, gz=gz)


def _apply_gm(obj):
    """Run gamma_method() on loaded Obs/Corr objects so dvalue/ddvalue are populated."""
    if isinstance(obj, (pe.Obs, pe.Corr)):
        obj.gm()
    elif isinstance(obj, dict):
        for v in obj.values():
            _apply_gm(v)
    elif isinstance(obj, (list, tuple, np.ndarray)):
        for item in obj:
            _apply_gm(item)
    return obj


def load_obs_json(path, verbose=False, gz=True):
    """Load an object previously saved with save_obs_json, preserving dict keys and Obs correlations."""
    data = pe.input.json.load_json(str(path), verbose=verbose, gz=gz, full_output=True)
    obsdata = data["obsdata"]
    desc = data.get("description", "")

    if isinstance(desc, str) and desc.startswith("{"):
        try:
            meta = json.loads(desc)
        except json.JSONDecodeError:
            meta = None
        if isinstance(meta, dict) and "__dict_structure__" in meta:
            result = _unflatten_dict(meta["__dict_structure__"], obsdata)
            return _apply_gm(result)

    if isinstance(obsdata, list) and len(obsdata) == 1:
        obsdata = obsdata[0]
    return _apply_gm(obsdata)


# =============================================================================
# Correlator Catalog & Save/Load Helpers
# =============================================================================


def make_operator(dataset, component="re", vev_sub=False, prefactor=1.0):
    """Build a standard dictionary describing one operator from an HDF5 file."""
    return {
        "dataset": str(dataset),
        "component": str(component),
        "vev_sub": bool(vev_sub),
        "prefactor": float(prefactor),
    }


def _to_plain_python(value):
    """Convert NumPy values and nested containers into plain Python types for JSON."""
    if isinstance(value, dict):
        return {str(k): _to_plain_python(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_plain_python(v) for v in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def _metadata_hash(metadata):
    """Create a short fixed-length fingerprint from a metadata dictionary."""
    serialized = json.dumps(metadata, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()[:8]


def _safe_label(text):
    """Keep only filename-safe characters in a short readable label."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(text)).strip("_")


def _build_correlator_path(metadata):
    """Choose the subfolder and readable filename for a cached correlator file."""
    kind = metadata["kind"]
    if kind == "2pt":
        base_dir = RESULTS_2PT_DIR
    elif kind == "3pt":
        base_dir = RESULTS_3PT_DIR
    else:
        raise ValueError(f"Expected kind to be '2pt' or '3pt', got {kind!r}.")

    ensemble = _safe_label(metadata["ensemble"])
    parts = [_safe_label(metadata.get("level", "corr"))]

    # Include a short operator tag so files are easy to recognize in the folder
    operators = metadata.get("operators", {})
    if isinstance(operators, dict):
        op_tag_source = operators.get("ins") or operators.get("sink")
        if isinstance(op_tag_source, dict) and "dataset" in op_tag_source:
            parts.append(_safe_label(op_tag_source["dataset"].split("/")[-1]))

    if "ts" in metadata and metadata["ts"] is not None:
        parts.append(f"ts{metadata['ts']}")

    stem = "_".join(p for p in parts if p)
    digest = _metadata_hash(metadata)
    return base_dir / ensemble / f"{stem}__{digest}.json.gz"


def _read_catalog(catalog_path=None):
    """Read the list of saved entries from catalog.json, or start empty if missing."""
    path = Path(catalog_path) if catalog_path is not None else CATALOG_PATH
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _write_catalog(entries, catalog_path=None):
    """Write the catalog list back to catalog.json."""
    path = Path(catalog_path) if catalog_path is not None else CATALOG_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(entries, f, indent=2)


def _values_equal(stored, requested):
    """Compare two single values, allowing tiny floating-point rounding differences."""
    if isinstance(stored, float) and isinstance(requested, (int, float)) and not isinstance(requested, bool):
        return bool(np.isclose(stored, float(requested)))
    if isinstance(requested, float) and isinstance(stored, (int, float)) and not isinstance(stored, bool):
        return bool(np.isclose(float(stored), requested))
    return stored == requested


def _matches_dict(entry_dict, filter_dict, defaults=None, in_operators=False):
    """Check whether a saved dictionary matches all keys given in a filter dictionary."""
    if not isinstance(entry_dict, dict):
        return False

    for key, wanted in filter_dict.items():
        # Look up the field on the saved entry, falling back to a default if the field is missing
        if key in entry_dict:
            actual = entry_dict[key]
        elif defaults is not None and key in defaults:
            actual = defaults[key]
        else:
            actual = None

        # Match nested dictionaries partially so callers only have to specify fields that matter
        if isinstance(wanted, dict):
            next_defaults = OPERATOR_DEFAULTS if in_operators else None
            next_in_ops = key == "operators"
            if not _matches_dict(actual, wanted, defaults=next_defaults, in_operators=next_in_ops):
                return False
        else:
            if not _values_equal(actual, wanted):
                return False

    return True


def _flatten_metadata_paths(d, prefix="", in_operators=False):
    """Turn nested dictionaries into dot-separated key names for readable error messages."""
    flat = {}
    for k, v in d.items():
        full_key = f"{prefix}.{k}" if prefix else str(k)
        if isinstance(v, dict):
            # Fill in missing operator defaults so differences are shown clearly
            if in_operators:
                v = {**OPERATOR_DEFAULTS, **v}
            flat.update(_flatten_metadata_paths(v, prefix=full_key, in_operators=(k == "operators")))
        else:
            flat[full_key] = v
    return flat


def _find_differing_fields(meta_list):
    """Find every metadata field whose value is not identical across all matched entries."""
    flattened = [_flatten_metadata_paths(m) for m in meta_list]
    all_keys = sorted({k for item in flattened for k in item})

    diffs = {}
    for key in all_keys:
        values = []
        for item in flattened:
            val = item.get(key, METADATA_DEFAULTS.get(key))
            if not any(_values_equal(existing, val) for existing in values):
                values.append(val)
        if len(values) > 1:
            diffs[key] = values
    return diffs


def save_correlator(data, metadata, overwrite=False, catalog_path=None):
    """Save a correlator array to results/ and record its metadata in catalog.json."""
    # Validate required top-level fields and convert values to JSON-friendly Python types
    if "kind" not in metadata or "ensemble" not in metadata:
        raise ValueError("Metadata must include at least 'kind' ('2pt' or '3pt') and 'ensemble'.")
    norm_meta = _to_plain_python(metadata)

    # Fill in operator defaults when saving so every stored file is self-describing
    if isinstance(norm_meta.get("operators"), dict):
        norm_meta["operators"] = {
            role: {**OPERATOR_DEFAULTS, **op} if isinstance(op, dict) else op
            for role, op in norm_meta["operators"].items()
        }

    # Check whether an entry with this exact metadata is already recorded in the catalog
    entries = _read_catalog(catalog_path)
    target_path = _build_correlator_path(norm_meta)
    rel_file = target_path.relative_to(RESULTS_DIR).as_posix()

    existing_idx = next(
        (i for i, e in enumerate(entries) if e["metadata"] == norm_meta),
        None,
    )
    if existing_idx is not None and not overwrite and target_path.exists():
        return target_path

    # Save the data file with its metadata stored inside the file description as well
    save_obs_json(
        data,
        target_path,
        description=json.dumps(norm_meta, sort_keys=True),
        gz=True,
    )

    # Add a new catalog entry or replace the existing entry when overwriting
    record = {"file": rel_file, "metadata": norm_meta}
    if existing_idx is not None:
        entries[existing_idx] = record
    else:
        entries.append(record)
    _write_catalog(entries, catalog_path)
    return target_path


def list_correlators(catalog_path=None, **filters):
    """Return metadata dicts for all cached correlators matching the given filter fields."""
    entries = _read_catalog(catalog_path)
    norm_filters = _to_plain_python(filters)
    return [
        entry["metadata"]
        for entry in entries
        if _matches_dict(entry["metadata"], norm_filters, defaults=METADATA_DEFAULTS)
    ]


def load_correlator(catalog_path=None, **filters):
    """Load the single cached correlator matching the given metadata filters."""
    entries = _read_catalog(catalog_path)
    norm_filters = _to_plain_python(filters)

    # Collect all catalog entries that match the requested filters
    matches = [
        entry
        for entry in entries
        if _matches_dict(entry["metadata"], norm_filters, defaults=METADATA_DEFAULTS)
    ]

    if len(matches) == 0:
        raise FileNotFoundError(f"No cached correlator matched filters: {norm_filters}")

    if len(matches) > 1:
        diffs = _find_differing_fields([m["metadata"] for m in matches])
        diff_summary = ", ".join(f"{k} ({v})" for k, v in diffs.items())
        raise ValueError(
            f"Ambiguous query: {len(matches)} cached entries matched. "
            f"They differ in: {diff_summary}"
        )

    # Load and return the uniquely matched correlator file
    file_path = RESULTS_DIR / matches[0]["file"]
    return load_obs_json(file_path, verbose=False, gz=True)
