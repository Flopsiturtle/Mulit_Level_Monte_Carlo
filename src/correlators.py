import numpy as np
import pyerrors as pe


# =============================================================================
# Init / Helper Functions
# =============================================================================


def classify_region_dt1p9_dt1p4(x):
    ID = [-1, -1]
    B1 = [9, 19, 29, 39]
    B2 = [4, 14, 24, 34]
    regions = np.array(
        [
            [[0, 1, 2, 3], [5, 6, 7, 8]],
            [[10, 11, 12, 13], [15, 16, 17, 18]],
            [[20, 21, 22, 23], [25, 26, 27, 28]],
            [[30, 31, 32, 33], [35, 36, 37, 38]],
        ]
    )
    if x in regions:
        ID = np.argwhere(regions == x)[0][:-1]
    if x in B2:
        ID[0] = B2.index(x)
    return ID


def classify_region_dt1p19_dt1p4(x):
    ID = [-1, -1]
    B1 = [19, 39]
    B2 = [4, 9, 14, 24, 29, 34]
    regions = np.array(
        [
            [[0, 1, 2, 3], [5, 6, 7, 8], [10, 11, 12, 13], [15, 16, 17, 18]],
            [[20, 21, 22, 23], [25, 26, 27, 28], [30, 31, 32, 33], [35, 36, 37, 38]],
        ]
    )
    if x in regions:
        ID = np.argwhere(regions == x)[0][:-1]
    if x in B2:
        ID[0] = int(x // 19)
    return ID


# Domain boundaries and region classifiers keyed by ensemble name
ENSEMBLE_GEOMETRY = {
    "dt1p9_dt1p4": {
        "classify_fn": classify_region_dt1p9_dt1p4,
        "primary_bounds": (9, 19, 29, 39),
        "sub_bounds": (4, 14, 24, 34),
    },
    "dt1p19_dt1p4": {
        "classify_fn": classify_region_dt1p19_dt1p4,
        "primary_bounds": (19, 39),
        "sub_bounds": (4, 9, 14, 24, 29, 34),
    },
}

# Reference 2pt plateau fit results (value, error) keyed by ensemble name
REFERENCE_MASSES = {
    "dt1p19_dt1p4": {
        "m_G": (0.6102, 0.0066),      # A1_P+ 2lvl combined diff [6, 12]
        "delta_E": (0.6444, 0.0315),  # EMT2-A1_P+ 2lvl combined cosh [4, 9]
    },
}


def translate(peCorr):
    """Extract central values, errors, and errors-of-errors from an Obs or sequence of Obs."""
    if isinstance(peCorr, pe.Obs):
        return [peCorr.value, peCorr.dvalue, peCorr.ddvalue]

    vals = []
    error = []
    derror = []

    # Convert each entry, turning missing (None) slices into NaN for plotting
    for c in peCorr:
        if c is None:
            vals.append(np.nan)
            error.append(np.nan)
            derror.append(np.nan)
            continue
        try:
            vals.append(c.value)
            error.append(c.dvalue)
            derror.append(c.ddvalue)
        except AttributeError:
            print("AttributeError on:", c)
            vals.append(np.nan)
            error.append(np.nan)
            derror.append(np.nan)

    return vals, error, derror


def _wmean_1d(obs_seq):
    """Compute one inverse-variance weighted average from a 1D sequence of Obs."""
    w_sum = 0.0
    obs_sum = 0

    # Weight each non-empty observable by the inverse of its squared error
    for obs in obs_seq:
        if obs is None:
            continue
        weight = obs.dvalue**-2
        w_sum += weight
        obs_sum += obs * weight

    if w_sum == 0.0:
        return None

    avg = obs_sum / w_sum
    avg.gm()
    return avg


def wmean(data, ensemble=None):
    """Compute inverse-variance weighted averages over a 1D sequence or a 2D (t0, t) matrix.

    - 1D input (list, 1D array, or pe.Corr): returns a single weighted pe.Obs.
    - 2D input without ensemble: averages along axis 0 (t0) and returns one pe.Corr.
    - 2D input with ensemble: averages along axis 0 in one pass and returns
      {'all': pe.Corr, 'cross': pe.Corr, 'same': pe.Corr} split by level-2 domains.
    """
    # Handle 1D sequences of observables directly
    if not (isinstance(data, np.ndarray) and data.ndim == 2):
        return _wmean_1d(data)

    # For a 2D matrix without an ensemble tag, compute a single weighted average per column
    T, n_cols = data.shape
    if ensemble is None:
        corr = pe.Corr([_wmean_1d(data[:, j]) for j in range(n_cols)])
        corr.gm()
        return corr

    # Precompute the level-2 domain index once for every source time slice
    classify_fn = ENSEMBLE_GEOMETRY[ensemble]["classify_fn"]
    lvl2_region = [classify_fn(t0)[0] for t0 in range(T)]

    all_list = []
    cross_list = []
    same_list = []

    # Loop over separations and accumulate cross-domain and same-domain sums in one pass
    for t in range(n_cols):
        w_cross = 0.0
        obs_cross = 0
        w_same = 0.0
        obs_same = 0

        for t0 in range(T):
            obs = data[t0, t]
            if obs is None:
                continue

            weight = obs.dvalue**-2
            weighted = obs * weight

            r0 = lvl2_region[t0]
            r1 = lvl2_region[(t0 + t) % T]
            if r0 >= 0 and r1 >= 0 and r0 != r1:
                w_cross += weight
                obs_cross += weighted
            else:
                # Include pairs in the same level-2 region and pairs touching a frozen boundary
                w_same += weight
                obs_same += weighted

        # Build the three channel averages from the two disjoint sums
        c_cross = obs_cross / w_cross if w_cross > 0.0 else None
        c_same = obs_same / w_same if w_same > 0.0 else None

        if w_cross > 0.0 and w_same > 0.0:
            c_all = (obs_cross + obs_same) / (w_cross + w_same)
        elif w_cross > 0.0:
            c_all = obs_cross / w_cross
        elif w_same > 0.0:
            c_all = obs_same / w_same
        else:
            c_all = None

        all_list.append(c_all)
        cross_list.append(c_cross)
        same_list.append(c_same)

    # Wrap each channel as a pe.Corr and evaluate its errors once
    result = {
        "all": pe.Corr(all_list),
        "cross": pe.Corr(cross_list),
        "same": pe.Corr(same_list),
    }
    for corr in result.values():
        corr.gm()
    return result


def symmetrize_3pt(corr, ts=None):
    """Symmetrize a t0-averaged 3pt correlator by averaging tau with ts - tau."""
    # Determine the source-sink separation from the sequence length when not passed explicitly
    n = corr.T if isinstance(corr, pe.Corr) else len(corr)
    sep = n - 1 if ts is None else int(ts)

    # Combine each forward slice tau with its mirrored backward slice ts - tau
    sym = [None] * (sep + 1)
    for tau in range(sep // 2 + 1):
        c_fwd = corr[tau]
        c_bwd = corr[sep - tau]
        val = c_fwd if tau == sep - tau else (c_fwd + c_bwd) / 2
        sym[tau] = val
        sym[sep - tau] = val

    # Package the symmetrized slices into a pe.Corr and compute their errors
    result = pe.Corr(sym)
    result.gm()
    return result


def effective_mass(corr, T_max=None, mode="combined", variant=None, diff=True):
    """Compute effective mass from a pe.Corr or a wmean channel dict {'all', 'cross', 'same'}."""
    # Default to sinh for anti-symmetric difference correlators and cosh for standard correlators
    if variant is None:
        variant = "sinh" if diff else "cosh"

    # Optionally take the forward difference to cancel constant offsets, then keep [0, t_end)
    def _prepare(c, t_end):
        if diff:
            c = -c.deriv("forward")
        if t_end is None or t_end >= c.T:
            return c
        return pe.Corr([c[t] for t in range(t_end)], padding=[0, c.T - t_end])

    # Select or combine channels when given a wmean channel dict
    if isinstance(corr, dict):
        if mode == "combined":
            m_same = _prepare(corr["same"], T_max).m_eff(variant=variant)
            m_cross = _prepare(corr["cross"], T_max).m_eff(variant=variant)
            m_same.gm()
            m_cross.gm()
            T_full = corr["same"].T
            n_pts = min(m_same.T, m_cross.T) if T_max is None else min(T_max - 1, m_same.T, m_cross.T)
            meff = pe.Corr(
                [wmean([m_same[t], m_cross[t]]) for t in range(n_pts)],
                padding=[0, T_full - n_pts],
            )
            meff.gm()
            return meff
        if mode not in corr:
            raise KeyError(f"Unknown mode {mode!r}; expected 'combined' or one of {list(corr.keys())}.")
        corr_use = _prepare(corr[mode], T_max)
    else:
        corr_use = _prepare(corr, T_max)

    # Compute the effective mass and evaluate its errors
    meff = corr_use.m_eff(variant=variant)
    meff.gm()
    return meff


def dist_to_boundaries(t, bounds=(9, 19, 29, 39), T=40):
    """Computes the shortest distance to the nearest boundary on a periodic lattice of extent T."""
    t_arr = np.asarray(t)
    diffs = np.abs(t_arr[..., np.newaxis] - np.asarray(bounds))
    periodic_diffs = np.minimum(diffs, T - diffs)
    return np.min(periodic_diffs, axis=-1)


# =============================================================================
# Multi-Level 2pt and 3pt Core Implementations
# =============================================================================


def _corr_2pt_2lvl(dset, t0, t, ensemble):
    """Compute a connected 2-point correlator with domain factorization and safe boundary handling."""
    T = dset[0].shape[-1]
    t1 = (t0 + t) % T

    # Classify the level-1 region and level-2 subregion of both time slices
    classify_fn = ENSEMBLE_GEOMETRY[ensemble]["classify_fn"]
    p1 = classify_fn(t0)
    p0 = classify_fn(t1)

    o0 = dset[0][:, :, :, t1]
    o1 = dset[1][:, :, :, t0]

    # Compute the single-operator averages for the disconnected VEV product
    o0_12 = np.mean(o0, axis=(1, 2))
    o1_12 = np.mean(o1, axis=(1, 2))
    vev = pe.Obs([o0_12], [ensemble]) * pe.Obs([o1_12], [ensemble])

    # Keep the product unfactorized when operators share a subregion, touch a primary boundary,
    # or lie in the same level-1 region with either operator on a sub-interval boundary
    same_subregion = np.all(p0 == p1)
    on_primary_bound = (p0[0] == -1) or (p1[0] == -1)
    same_lvl1_with_sub_bound = (p0[0] == p1[0]) and ((p0[1] == -1) or (p1[1] == -1))

    if same_subregion or on_primary_bound or same_lvl1_with_sub_bound:
        # (((01)))
        m01 = np.mean(o0 * o1, axis=(1, 2))
    elif p0[0] == p1[0]:
        # (((0)(1)))
        m01 = np.mean(np.mean(o0, axis=2) * np.mean(o1, axis=2), axis=1)
    else:
        # (((0))((1)))
        m01 = o0_12 * o1_12

    # Subtract the disconnected part and evaluate errors
    corr = pe.Obs([m01], [ensemble]) - vev
    corr.gm()
    return corr


def _corr_3pt_3lvl(dset, t0, tau, ts, ensemble):
    """Compute a connected 3-point correlator with matched factorization in its VEV subtraction."""
    T = dset[0].shape[-1]
    t1 = (t0 + tau) % T
    t2 = (t0 + ts) % T

    # Classify the level-1 region and level-2 subregion for source (p2), insertion (p1), and sink (p0)
    classify_fn = ENSEMBLE_GEOMETRY[ensemble]["classify_fn"]
    p2 = classify_fn(t0)
    p1 = classify_fn(t1)
    p0 = classify_fn(t2)

    o0 = dset[0][:, :, :, t2]
    o1 = dset[1][:, :, :, t1]
    o2 = dset[2][:, :, :, t0]

    # Precompute level-2 averages and full inner averages reused across the 3pt term and VEV marginals
    o0_2 = np.mean(o0, axis=2)
    o1_2 = np.mean(o1, axis=2)
    o2_2 = np.mean(o2, axis=2)

    o0_12 = np.mean(o0_2, axis=1)
    o1_12 = np.mean(o1_2, axis=1)
    o2_12 = np.mean(o2_2, axis=1)

    # Choose the 3-point factorization and build the three 2-point marginals using the exact same scheme
    if (
        (np.all(p2 == p1) and np.all(p2 == p0))
        or (p1[0] == -1)
        or (p1[1] == -1 and p2[0] == p0[0] and p2[0] == p1[0])
    ):
        # (((210))) — unfactorized 1-level product (same subregion, or insertion on a coupling boundary)
        m012 = np.mean(o0 * o1 * o2, axis=(1, 2))
        m01 = np.mean(o0 * o1, axis=(1, 2))
        m02 = np.mean(o0 * o2, axis=(1, 2))
        m12 = np.mean(o1 * o2, axis=(1, 2))
    elif np.all(p2 == p1) and (p0[0] == p2[0]):
        # (((21)(0))) — all in one level-1 region; source and insertion share a level-2 subregion
        m012 = np.mean(np.mean(o2 * o1, axis=2) * o0_2, axis=1)
        m01 = np.mean(o0_2 * o1_2, axis=1)
        m02 = np.mean(o0_2 * o2_2, axis=1)
        m12 = np.mean(o1 * o2, axis=(1, 2))
    elif np.all(p2 == p0) and (p1[0] == p2[0]):
        # (((20)(1))) — all in one level-1 region; source and sink share a level-2 subregion
        m012 = np.mean(np.mean(o0 * o2, axis=2) * o1_2, axis=1)
        m01 = np.mean(o0_2 * o1_2, axis=1)
        m02 = np.mean(o0 * o2, axis=(1, 2))
        m12 = np.mean(o1_2 * o2_2, axis=1)
    elif np.all(p1 == p0) and (p1[0] == p2[0]):
        # (((10)(2))) — all in one level-1 region; insertion and sink share a level-2 subregion
        m012 = np.mean(np.mean(o1 * o0, axis=2) * o2_2, axis=1)
        m01 = np.mean(o0 * o1, axis=(1, 2))
        m02 = np.mean(o0_2 * o2_2, axis=1)
        m12 = np.mean(o1_2 * o2_2, axis=1)
    elif p2[0] == p1[0] and p1[0] == p0[0]:
        # (((2)(1)(0))) — all in one level-1 region across three distinct level-2 subregions
        m012 = np.mean(o2_2 * o1_2 * o0_2, axis=1)
        m01 = np.mean(o0_2 * o1_2, axis=1)
        m02 = np.mean(o0_2 * o2_2, axis=1)
        m12 = np.mean(o1_2 * o2_2, axis=1)
    elif np.all(p2 == p1) or (p2[0] == p1[0] and p1[1] == -1):
        # (((21))((0))) — source and insertion unfactorized in one level-1 region; sink in another
        m012 = np.mean(o2 * o1, axis=(1, 2)) * o0_12
        m01 = o0_12 * o1_12
        m02 = o0_12 * o2_12
        m12 = np.mean(o1 * o2, axis=(1, 2))
    elif np.all(p2 == p0):
        # (((20))((1))) — source and sink unfactorized in one level-1 region; insertion in another
        m012 = np.mean(o0 * o2, axis=(1, 2)) * o1_12
        m01 = o0_12 * o1_12
        m02 = np.mean(o0 * o2, axis=(1, 2))
        m12 = o1_12 * o2_12
    elif np.all(p1 == p0) or (p0[0] == p1[0] and p1[1] == -1):
        # (((10))((2))) — insertion and sink unfactorized in one level-1 region; source in another
        m012 = np.mean(o1 * o0, axis=(1, 2)) * o2_12
        m01 = np.mean(o0 * o1, axis=(1, 2))
        m02 = o0_12 * o2_12
        m12 = o1_12 * o2_12
    elif p2[0] == p1[0]:
        # (((2)(1))((0))) — source and insertion in separate subregions of one level-1 region; sink in another
        m012 = np.mean(o2_2 * o1_2, axis=1) * o0_12
        m01 = o0_12 * o1_12
        m02 = o0_12 * o2_12
        m12 = np.mean(o1_2 * o2_2, axis=1)
    elif p2[0] == p0[0]:
        # (((2)(0))((1))) — source and sink in separate subregions of one level-1 region; insertion in another
        m012 = np.mean(o0_2 * o2_2, axis=1) * o1_12
        m01 = o0_12 * o1_12
        m02 = np.mean(o0_2 * o2_2, axis=1)
        m12 = o1_12 * o2_12
    elif p1[0] == p0[0]:
        # (((1)(0))((2))) — insertion and sink in separate subregions of one level-1 region; source in another
        m012 = np.mean(o1_2 * o0_2, axis=1) * o2_12
        m01 = np.mean(o0_2 * o1_2, axis=1)
        m02 = o0_12 * o2_12
        m12 = o1_12 * o2_12
    else:
        # (((2))((1))((0))) — all three operators in separate level-1 regions
        m012 = o1_12 * o2_12 * o0_12
        m01 = o0_12 * o1_12
        m02 = o0_12 * o2_12
        m12 = o1_12 * o2_12

    # Build the connected 3-point observable using the matched 2-point marginals
    v0 = pe.Obs([o0_12], [ensemble])
    v1 = pe.Obs([o1_12], [ensemble])
    v2 = pe.Obs([o2_12], [ensemble])

    c01 = pe.Obs([m01], [ensemble]) - v0 * v1
    c02 = pe.Obs([m02], [ensemble]) - v0 * v2
    c12 = pe.Obs([m12], [ensemble]) - v1 * v2

    vev = v2 * c01 + v1 * c02 + v0 * c12 + v0 * v1 * v2
    corr = pe.Obs([m012], [ensemble]) - vev
    corr.gm()
    return corr


# =============================================================================
# dt1p9_dt1p4 — 2pt-function
# =============================================================================


def corr_2pt_2lvl_dt1p9_dt1p4(dset, t0, t):
    return _corr_2pt_2lvl(dset, t0, t, "dt1p9_dt1p4")


def corr_2pt_1lvl_dt1p9_dt1p4(dset, t0, t):
    N0, N1, N2, T = dset[0].shape
    t1 = (t0 + t) % T

    VEV = pe.Obs([np.mean(dset[0][:, :, :, t1], axis=(1, 2))], ["dt1p9_dt1p4"]) * pe.Obs(
        [np.mean(dset[1][:, :, :, t0], axis=(1, 2))], ["dt1p9_dt1p4"]
    )
    corr = (
        pe.Obs(
            [np.mean(dset[0][:, :, :, t1] * dset[1][:, :, :, t0], axis=(1, 2))],
            ["dt1p9_dt1p4"],
        )
        - VEV
    )
    corr.gm()
    return corr



# =============================================================================
# dt1p9_dt1p4 — 3pt-function
# =============================================================================


def corr_3pt_3lvl_dt1p9_dt1p4(dset, t0, tau, ts):
    return _corr_3pt_3lvl(dset, t0, tau, ts, "dt1p9_dt1p4")


def corr_3pt_1lvl_dt1p9_dt1p4(dset, t0, tau, ts):
    N0, N1, N2, T = dset[0].shape
    t1 = (t0 + tau) % T
    t2 = (t0 + ts) % T

    VEV = (
        pe.Obs([np.mean(dset[2][:, :, :, t0], axis=(1, 2))], ["dt1p9_dt1p4"])
        * corr_2pt_1lvl_dt1p9_dt1p4((dset[0], dset[1]), t1, ts - tau)
        + pe.Obs([np.mean(dset[1][:, :, :, t1], axis=(1, 2))], ["dt1p9_dt1p4"])
        * corr_2pt_1lvl_dt1p9_dt1p4((dset[0], dset[2]), t0, ts)
        + pe.Obs([np.mean(dset[0][:, :, :, t2], axis=(1, 2))], ["dt1p9_dt1p4"])
        * corr_2pt_1lvl_dt1p9_dt1p4((dset[1], dset[2]), t0, tau)
        + pe.Obs([np.mean(dset[2][:, :, :, t0], axis=(1, 2))], ["dt1p9_dt1p4"])
        * pe.Obs([np.mean(dset[1][:, :, :, t1], axis=(1, 2))], ["dt1p9_dt1p4"])
        * pe.Obs([np.mean(dset[0][:, :, :, t2], axis=(1, 2))], ["dt1p9_dt1p4"])
    )

    corr = (
        pe.Obs(
            [
                np.mean(
                    dset[0][:, :, :, t2] * dset[1][:, :, :, t1] * dset[2][:, :, :, t0],
                    axis=(1, 2),
                )
            ],
            ["dt1p9_dt1p4"],
        )
        - VEV
    )
    corr.gm()
    return corr



# =============================================================================
# dt1p19_dt1p4 — 2pt-function
# =============================================================================


def corr_2pt_2lvl_dt1p19_dt1p4(dset, t0, t):
    return _corr_2pt_2lvl(dset, t0, t, "dt1p19_dt1p4")


def corr_2pt_1lvl_dt1p19_dt1p4(dset, t0, t):
    N0, N1, N2, T = dset[0].shape
    t1 = (t0 + t) % T

    VEV = pe.Obs(
        [np.mean(dset[0][:, :, :, t1], axis=(1, 2))], ["dt1p19_dt1p4"]
    ) * pe.Obs([np.mean(dset[1][:, :, :, t0], axis=(1, 2))], ["dt1p19_dt1p4"])
    corr = (
        pe.Obs(
            [np.mean(dset[0][:, :, :, t1] * dset[1][:, :, :, t0], axis=(1, 2))],
            ["dt1p19_dt1p4"],
        )
        - VEV
    )
    corr.gm()
    return corr



# =============================================================================
# dt1p19_dt1p4 — 3pt-function
# =============================================================================


def corr_3pt_3lvl_dt1p19_dt1p4(dset, t0, tau, ts):
    return _corr_3pt_3lvl(dset, t0, tau, ts, "dt1p19_dt1p4")


def corr_3pt_1lvl_dt1p19_dt1p4(dset, t0, tau, ts):
    N0, N1, N2, T = dset[0].shape
    t1 = (t0 + tau) % T
    t2 = (t0 + ts) % T

    VEV = (
        pe.Obs([np.mean(dset[2][:, :, :, t0], axis=(1, 2))], ["dt1p19_dt1p4"])
        * corr_2pt_1lvl_dt1p19_dt1p4((dset[0], dset[1]), t1, ts - tau)
        + pe.Obs([np.mean(dset[1][:, :, :, t1], axis=(1, 2))], ["dt1p19_dt1p4"])
        * corr_2pt_1lvl_dt1p19_dt1p4((dset[0], dset[2]), t0, ts)
        + pe.Obs([np.mean(dset[0][:, :, :, t2], axis=(1, 2))], ["dt1p19_dt1p4"])
        * corr_2pt_1lvl_dt1p19_dt1p4((dset[1], dset[2]), t0, tau)
        + pe.Obs([np.mean(dset[2][:, :, :, t0], axis=(1, 2))], ["dt1p19_dt1p4"])
        * pe.Obs([np.mean(dset[1][:, :, :, t1], axis=(1, 2))], ["dt1p19_dt1p4"])
        * pe.Obs([np.mean(dset[0][:, :, :, t2], axis=(1, 2))], ["dt1p19_dt1p4"])
    )

    corr = (
        pe.Obs(
            [
                np.mean(
                    dset[0][:, :, :, t2] * dset[1][:, :, :, t1] * dset[2][:, :, :, t0],
                    axis=(1, 2),
                )
            ],
            ["dt1p19_dt1p4"],
        )
        - VEV
    )
    corr.gm()
    return corr

