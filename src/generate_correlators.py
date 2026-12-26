import time
from pathlib import Path

import h5py
import numpy as np

from src.correlators import (
    corr_2pt_1lvl_dt1p19_dt1p4,
    corr_2pt_1lvl_dt1p9_dt1p4,
    corr_2pt_2lvl_dt1p19_dt1p4,
    corr_2pt_2lvl_dt1p9_dt1p4,
    corr_3pt_1lvl_dt1p19_dt1p4,
    corr_3pt_1lvl_dt1p9_dt1p4,
    corr_3pt_3lvl_dt1p19_dt1p4,
    corr_3pt_3lvl_dt1p9_dt1p4,
)
from src.io import _EMT_PREFACTOR, list_correlators, make_operator, save_correlator
from src.paths import DATA_DIR

# Map each ensemble name to its raw HDF5 data file
ENSEMBLE_FILES = {
    "dt1p9_dt1p4": DATA_DIR / "unified_data_dt1p9.h5",
    "dt1p19_dt1p4": DATA_DIR / "unified_data_cc0_1-200_301-350_dt1p19_dt1p4_mom.h5",
}

# Map (kind, ensemble, level) to the corresponding correlator function
CORRELATOR_FUNCTIONS = {
    ("2pt", "dt1p9_dt1p4", "1lvl"): corr_2pt_1lvl_dt1p9_dt1p4,
    ("2pt", "dt1p9_dt1p4", "2lvl"): corr_2pt_2lvl_dt1p9_dt1p4,
    ("2pt", "dt1p19_dt1p4", "1lvl"): corr_2pt_1lvl_dt1p19_dt1p4,
    ("2pt", "dt1p19_dt1p4", "2lvl"): corr_2pt_2lvl_dt1p19_dt1p4,
    ("3pt", "dt1p9_dt1p4", "1lvl"): corr_3pt_1lvl_dt1p9_dt1p4,
    ("3pt", "dt1p9_dt1p4", "3lvl"): corr_3pt_3lvl_dt1p9_dt1p4,
    ("3pt", "dt1p19_dt1p4", "1lvl"): corr_3pt_1lvl_dt1p19_dt1p4,
    ("3pt", "dt1p19_dt1p4", "3lvl"): corr_3pt_3lvl_dt1p19_dt1p4,
}


def _resolve_sample_counts(h5_path, dataset, N0=None, N1=None, N2=None):
    """Read the dataset dimensions from the HDF5 header without loading the array."""
    with h5py.File(h5_path, "r") as f:
        full_n0, full_n1, full_n2, full_t = f[dataset].shape[:4]

    use_n0 = full_n0 if N0 is None else int(N0)
    use_n1 = full_n1 if N1 is None else int(N1)
    use_n2 = full_n2 if N2 is None else int(N2)
    return use_n0, use_n1, use_n2, full_t


def load_operator_array(h5_path, op_spec, N0=None, N1=None, N2=None):
    """Read one operator array from an HDF5 file and apply its scaling and optional mean subtraction."""
    # Choose index 0 for the real part or index 1 for the imaginary part
    comp_idx = 0 if op_spec["component"] == "re" else 1

    with h5py.File(h5_path, "r") as f:
        arr = f[op_spec["dataset"]][:N0, :N1, :N2, :, comp_idx]

    # Multiply by any normalization factor attached to this operator
    if op_spec["prefactor"] != 1.0:
        arr = op_spec["prefactor"] * arr

    # Optionally subtract the average over all samples at each time slice
    if op_spec["vev_sub"]:
        arr = arr - np.mean(arr, axis=(0, 1, 2))

    return arr


def compute_2pt_matrix(corr_fn, dset):
    """Build a 2D array of two-point results indexed by [source_time, separation]."""
    T = dset[0].shape[-1]
    grid = np.empty((T, T), dtype=object)

    for t in range(T):
        for t0 in range(T):
            grid[t0, t] = corr_fn(dset, t0, t)

    return grid


def compute_3pt_matrix(corr_fn, dset, ts, tau_values=None):
    """Build a 2D array of three-point results indexed by [source_time, insertion_offset] for one ts."""
    T = dset[0].shape[-1]
    # Default to all lattice time slices so the saved matrix covers every insertion offset
    taus = list(range(T)) if tau_values is None else list(tau_values)
    grid = np.empty((T, len(taus)), dtype=object)

    for j, tau in enumerate(taus):
        for t0 in range(T):
            grid[t0, j] = corr_fn(dset, t0, tau, ts)

    return grid


def _is_already_cached(metadata):
    """Check whether an entry with the exact same metadata is already in the catalog."""
    candidates = list_correlators(
        kind=metadata["kind"],
        ensemble=metadata["ensemble"],
        level=metadata["level"],
    )
    return any(entry == metadata for entry in candidates)


def generate_and_save_2pt(
    ensemble,
    level,
    op_sink,
    op_src=None,
    N0=None,
    N1=None,
    N2=None,
    overwrite=False,
    h5_path=None,
):
    """Compute a full (t0, t) two-point matrix and save it to results/ if not already cached."""
    if op_src is None:
        op_src = op_sink

    src_file = Path(h5_path) if h5_path is not None else ENSEMBLE_FILES[ensemble]
    corr_fn = CORRELATOR_FUNCTIONS[("2pt", ensemble, level)]
    use_n0, use_n1, use_n2, _ = _resolve_sample_counts(src_file, op_sink["dataset"], N0, N1, N2)

    # Assemble the metadata record that identifies this calculation
    metadata = {
        "kind": "2pt",
        "ensemble": ensemble,
        "level": level,
        "N0": use_n0,
        "N1": use_n1,
        "N2": use_n2,
        "operators": {"sink": op_sink, "src": op_src},
        "axes": ["t0", "t"],
    }

    # Skip reading the large HDF5 file when this result is already saved
    if not overwrite and _is_already_cached(metadata):
        print(f"[skip] 2pt {ensemble} {level} (N0={use_n0}, N1={use_n1}, N2={use_n2}) already cached.")
        return None

    # Load only the operators needed, reusing the array if sink and source are identical
    t_start = time.perf_counter()
    print(f"[run]  2pt {ensemble} {level} (N0={use_n0}, N1={use_n1}, N2={use_n2})...")
    arr_sink = load_operator_array(src_file, op_sink, use_n0, use_n1, use_n2)
    arr_src = arr_sink if op_src == op_sink else load_operator_array(src_file, op_src, use_n0, use_n1, use_n2)

    # Run the calculation and store the resulting 2D array with its metadata
    grid = compute_2pt_matrix(corr_fn, (arr_sink, arr_src))
    out_path = save_correlator(grid, metadata, overwrite=overwrite)
    elapsed = time.perf_counter() - t_start
    print(f"[done] Saved {out_path.name} in {elapsed:.1f}s.")
    return out_path


def generate_and_save_3pt(
    ensemble,
    level,
    op_sink,
    op_ins,
    op_src=None,
    ts_list=(10,),
    tau_values=None,
    N0=None,
    N1=None,
    N2=None,
    overwrite=False,
    h5_path=None,
):
    """Compute (t0, tau) three-point matrices for each ts in ts_list and save them one by one."""
    if op_src is None:
        op_src = op_sink

    src_file = Path(h5_path) if h5_path is not None else ENSEMBLE_FILES[ensemble]
    corr_fn = CORRELATOR_FUNCTIONS[("3pt", ensemble, level)]
    use_n0, use_n1, use_n2, _ = _resolve_sample_counts(src_file, op_sink["dataset"], N0, N1, N2)

    # Check which ts values still need to be computed before loading any large arrays
    pending_jobs = []
    for ts in ts_list:
        metadata = {
            "kind": "3pt",
            "ensemble": ensemble,
            "level": level,
            "N0": use_n0,
            "N1": use_n1,
            "N2": use_n2,
            "operators": {"sink": op_sink, "ins": op_ins, "src": op_src},
            "axes": ["t0", "tau"],
            "ts": int(ts),
        }
        if not overwrite and _is_already_cached(metadata):
            print(f"[skip] 3pt {ensemble} {level} ts={ts} already cached.")
        else:
            pending_jobs.append((int(ts), metadata))

    if not pending_jobs:
        return []

    # Load each distinct operator array once and reuse it across all requested ts values
    print(f"[load] Reading operators for 3pt {ensemble} {level} (N0={use_n0}, N1={use_n1}, N2={use_n2})...")
    arr_sink = load_operator_array(src_file, op_sink, use_n0, use_n1, use_n2)
    arr_ins = (
        arr_sink
        if op_ins == op_sink
        else load_operator_array(src_file, op_ins, use_n0, use_n1, use_n2)
    )
    arr_src = (
        arr_sink
        if op_src == op_sink
        else (arr_ins if op_src == op_ins else load_operator_array(src_file, op_src, use_n0, use_n1, use_n2))
    )

    # Compute and save each ts separately so progress is kept even if a long run stops early
    saved_paths = []
    for ts, metadata in pending_jobs:
        t_start = time.perf_counter()
        print(f"[run]  3pt {ensemble} {level} ts={ts}...")
        grid = compute_3pt_matrix(corr_fn, (arr_sink, arr_ins, arr_src), ts, tau_values=tau_values)
        out_path = save_correlator(grid, metadata, overwrite=overwrite)
        elapsed = time.perf_counter() - t_start
        print(f"[done] Saved {out_path.name} in {elapsed:.1f}s.")
        saved_paths.append(out_path)

    return saved_paths


if __name__ == "__main__":
    # Define the glueball source/sink and EMT2 insertion operators
    op_glue = make_operator("Glueballs/momentum_0_0_0/iteration_3/shape_0/A1_P+")
    op_emt2 = make_operator(
        "EMT/momentum_0_0_0/iteration_0/representation_2",
        prefactor=-_EMT_PREFACTOR,
    )

    # Recompute and overwrite the full-statistics 3-point matrices for ts = 0..14
    generate_and_save_3pt(
        ensemble="dt1p19_dt1p4",
        level="3lvl",
        op_ins=op_emt2,
        op_sink=op_glue,
        op_src=op_glue,
        ts_list=range(15),
        overwrite=True,
    )
