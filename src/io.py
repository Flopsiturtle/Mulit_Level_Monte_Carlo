import json
from pathlib import Path

import h5py
import numpy as np
import pyerrors as pe

from src.paths import DATA_DIR

_EMT_PREFACTOR = 20**3 * 6.08 / 192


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
