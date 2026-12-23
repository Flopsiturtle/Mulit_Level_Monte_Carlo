import re

import numpy as np
import pyerrors as pe


# =============================================================================
# Init / Helper Functions
# =============================================================================


def test_zeros(data):
    zeros = np.where(data == 0)
    Nans = np.where(data == None)
    nans = np.where(data == np.nan)
    return zeros, Nans, nans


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


def translate(peCorr):
    if type(peCorr) is pe.obs.Obs:
        return [peCorr.value, peCorr.dvalue, peCorr.ddvalue]
    else:
        vals = []
        error = []
        derror = []

        for c in peCorr:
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


def wmean(peCorr):
    # print(peCorr)
    wObs = 0
    w = 0
    for obs in peCorr:
        weight = obs.dvalue**-2
        w += weight
        wObs += obs * weight
    wObs /= w
    wObs.gm()
    return wObs


def wmean_cross(peCorr, t, classify_fn=classify_region_dt1p19_dt1p4):
    T = peCorr.T
    wObs = 0
    w = 0
    for t0, obs in enumerate(peCorr):
        p0 = classify_fn(t0)
        p1 = classify_fn((t0 + t) % T)
        if p0[0] >= 0 and p1[0] >= 0 and p0[0] != p1[0]:
            weight = obs.dvalue**-2
            w += weight
            wObs += obs * weight
    if w == 0:
        return wmean(peCorr)
    wObs /= w
    wObs.gm()
    return wObs


def extract_metadata(func):
    """Extracts level type and domain decomposition signature from function name.

    Example: 'corr_2pt_1lvl_dt1p9_dt1p4' -> ('1-level', 'dt1p9_dt1p4')
    """
    name = getattr(func, "__name__", "")
    if not name and hasattr(func, "func"):
        name = getattr(func.func, "__name__", "")

    level_label = (
        "2-level" if "2lvl" in name else "1-level" if "1lvl" in name else name
    )

    match = re.search(r"(dt\w+)", name)
    decomp_tag = match.group(1) if match else "default"

    return level_label, decomp_tag


def dist_to_boundaries(t, bounds=(9, 19, 29, 39), T=40):
    """Computes the shortest distance to the nearest boundary on a periodic lattice of extent T."""
    t_arr = np.asarray(t)
    diffs = np.abs(t_arr[..., np.newaxis] - np.asarray(bounds))
    periodic_diffs = np.minimum(diffs, T - diffs)
    return np.min(periodic_diffs, axis=-1)


def t0_loop(corr, dset, *times):
    T = dset[0].shape[-1]
    Corr = pe.Corr([corr(dset, t0, *times) for t0 in range(T)])

    Corr.gm()
    return Corr


def t_loop(corr, dset, *times):
    T = dset[0].shape[-1]
    Corr = pe.Corr([corr(dset, *times, t) for t in range(T)])

    Corr.gm()
    return Corr


# =============================================================================
# dt1p9_dt1p4 — 2pt-function
# =============================================================================


def corr_2pt_2lvl_dt1p9_dt1p4(dset, t0, t):
    N0, N1, N2, T = dset[0].shape
    t1 = (t0 + t) % T
    p1 = classify_region_dt1p9_dt1p4(t0)
    p0 = classify_region_dt1p9_dt1p4(t1)

    VEV = pe.Obs([np.mean(dset[0][:, :, :, t1], axis=(1, 2))], ["dt1p9_dt1p4"]) * pe.Obs(
        [np.mean(dset[1][:, :, :, t0], axis=(1, 2))], ["dt1p9_dt1p4"]
    )

    if np.all(p0 == p1):
        # (((01)))
        corr = (
            pe.Obs(
                [np.mean(dset[0][:, :, :, t1] * dset[1][:, :, :, t0], axis=(1, 2))],
                ["dt1p9_dt1p4"],
            )
            - VEV
        )
    elif p0[0] == p1[0]:
        # (((0)(1)))
        corr = (
            pe.Obs(
                [
                    np.mean(
                        np.mean(dset[0][:, :, :, t1], axis=2)
                        * np.mean(dset[1][:, :, :, t0], axis=2),
                        axis=1,
                    )
                ],
                ["dt1p9_dt1p4"],
            )
            - VEV
        )
    else:
        # (((0))((1)))
        corr = (
            pe.Obs(
                [
                    np.mean(dset[0][:, :, :, t1], axis=(1, 2))
                    * np.mean(dset[1][:, :, :, t0], axis=(1, 2))
                ],
                ["dt1p9_dt1p4"],
            )
            - VEV
        )
    corr.gm()
    return corr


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


def corr_2pt_2lvl_dt1p9(dset, t0, t):
    T = dset[0].shape[-1]
    t1 = (t0 + t) % T
    if dset[0].ndim == 4:
        dset = (dset[0][:, :, 0, :], dset[1][:, :, 0, :])

    p1 = classify_region_dt1p9_dt1p4(t0)
    p0 = classify_region_dt1p9_dt1p4(t1)

    VEV = pe.Obs([np.mean(dset[0][:, :, t1], axis=1)], ["dt1p9_dt1p4"]) * pe.Obs(
        [np.mean(dset[1][:, :, t0], axis=1)], ["dt1p9_dt1p4"]
    )

    if p0[0] == p1[0] or np.any([p0[0], p1[0]] == -1):
        # ((01))
        corr = (
            pe.Obs(
                [np.mean(dset[0][:, :, t1] * dset[1][:, :, t0], axis=1)],
                ["dt1p9_dt1p4"],
            )
            - VEV
        )
    else:
        # ((0)(1))
        corr = (
            pe.Obs(
                [
                    np.mean(dset[0][:, :, t1], axis=1)
                    * np.mean(dset[1][:, :, t0], axis=1)
                ],
                ["dt1p9_dt1p4"],
            )
            - VEV
        )
    corr.gm()
    return corr


def corr_2pt_1lvl_dt1p9(dset, t0, t):
    N0, N1, T = dset[0].shape
    t1 = (t0 + t) % T
    if dset[0].ndim == 4:
        dset = (dset[0][:, :, 0, :], dset[1][:, :, 0, :])
    VEV = pe.Obs([np.mean(dset[0][:, :, t1], axis=1)], ["dt1p9_dt1p4"]) * pe.Obs(
        [np.mean(dset[1][:, :, t0], axis=1)], ["dt1p9_dt1p4"]
    )

    corr = (
        pe.Obs(
            [np.mean(dset[0][:, :, t1] * dset[1][:, :, t0], axis=1)],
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
    N0, N1, N2, T = dset[0].shape
    t1 = (t0 + tau) % T
    t2 = (t0 + ts) % T

    p2 = classify_region_dt1p9_dt1p4(t0)
    p1 = classify_region_dt1p9_dt1p4(t1)
    p0 = classify_region_dt1p9_dt1p4(t2)
    VEV = (
        pe.Obs([np.mean(dset[2][:, :, :, t0], axis=(1, 2))], ["dt1p9_dt1p4"])
        * corr_2pt_2lvl_dt1p9_dt1p4((dset[0], dset[1]), t1, ts - tau)
        + pe.Obs([np.mean(dset[1][:, :, :, t1], axis=(1, 2))], ["dt1p9_dt1p4"])
        * corr_2pt_2lvl_dt1p9_dt1p4((dset[0], dset[2]), t0, ts)
        + pe.Obs([np.mean(dset[0][:, :, :, t2], axis=(1, 2))], ["dt1p9_dt1p4"])
        * corr_2pt_2lvl_dt1p9_dt1p4((dset[1], dset[2]), t0, tau)
        + pe.Obs([np.mean(dset[2][:, :, :, t0], axis=(1, 2))], ["dt1p9_dt1p4"])
        * pe.Obs([np.mean(dset[1][:, :, :, t1], axis=(1, 2))], ["dt1p9_dt1p4"])
        * pe.Obs([np.mean(dset[0][:, :, :, t2], axis=(1, 2))], ["dt1p9_dt1p4"])
    )

    # one level algorithm
    if (
        (np.all(p2 == p1) and np.all(p2 == p0))
        or (np.all(p1 == [-1, -1]))
        or (p1[1] == -1 and p2[0] == p0[0] and p2[0] == p1[0])
    ):
        # if (all are in same lvl3 region) or (EMT on lvl2 boundary) or (all in same level 2 region and EMT on lvl3 boundary)
        # print(t0+tau, "(((210)))")
        corr = (
            pe.Obs(
                [
                    np.mean(
                        dset[0][:, :, :, t2]
                        * dset[1][:, :, :, t1]
                        * dset[2][:, :, :, t0],
                        axis=(1, 2),
                    )
                ],
                ["dt1p9_dt1p4"],
            )
            - VEV
        )
    elif np.all(p2 == p1) and (p0[0] == p2[0]):
        # print("(((21)(0)))")
        corr = (
            pe.Obs(
                [
                    np.mean(
                        np.mean(dset[2][:, :, :, t0] * dset[1][:, :, :, t1], axis=2)
                        * np.mean(dset[0][:, :, :, t2], axis=2),
                        axis=1,
                    )
                ],
                ["dt1p9_dt1p4"],
            )
            - VEV
        )
    elif np.all(p2 == p0) and (p1[0] == p2[0]):
        # print("(((20)(1)))")
        corr = (
            pe.Obs(
                [
                    np.mean(
                        np.mean(dset[0][:, :, :, t2] * dset[2][:, :, :, t0], axis=2)
                        * np.mean(dset[1][:, :, :, t1], axis=2),
                        axis=1,
                    )
                ],
                ["dt1p9_dt1p4"],
            )
            - VEV
        )
    elif np.all(p1 == p0) and (p1[0] == p2[0]):
        # print("(((10)(2)))")
        corr = (
            pe.Obs(
                [
                    np.mean(
                        np.mean(dset[1][:, :, :, t1] * dset[0][:, :, :, t2], axis=2)
                        * np.mean(dset[2][:, :, :, t0], axis=2),
                        axis=1,
                    )
                ],
                ["dt1p9_dt1p4"],
            )
            - VEV
        )
    elif np.all(p2 == p1) or (p2[0] == p1[0] and p1[1] == -1):
        # print("(((21))((0)))")
        corr = (
            pe.Obs(
                [
                    np.mean(dset[2][:, :, :, t0] * dset[1][:, :, :, t1], axis=(1, 2))
                    * np.mean(dset[0][:, :, :, t2], axis=(1, 2))
                ],
                ["dt1p9_dt1p4"],
            )
            - VEV
        )
    elif np.all(p2 == p0):
        # print("(((20))((1)))")
        corr = (
            pe.Obs(
                [
                    np.mean(dset[0][:, :, :, t2] * dset[2][:, :, :, t0], axis=(1, 2))
                    * np.mean(dset[1][:, :, :, t1], axis=(1, 2))
                ],
                ["dt1p9_dt1p4"],
            )
            - VEV
        )
    elif np.all(p1 == p0) or (p0[0] == p1[0] and p1[1] == -1):
        # print("(((10))((2)))")
        corr = (
            pe.Obs(
                [
                    np.mean(dset[1][:, :, :, t1] * dset[0][:, :, :, t2], axis=(1, 2))
                    * np.mean(dset[2][:, :, :, t0], axis=(1, 2))
                ],
                ["dt1p9_dt1p4"],
            )
            - VEV
        )
    elif p2[0] == p1[0]:
        # print("(((2)(1))((0)))")
        corr = (
            pe.Obs(
                [
                    np.mean(
                        np.mean(dset[2][:, :, :, t0], axis=2)
                        * np.mean(dset[1][:, :, :, t1], axis=2),
                        axis=1,
                    )
                    * np.mean(dset[0][:, :, :, t2], axis=(1, 2))
                ],
                ["dt1p9_dt1p4"],
            )
            - VEV
        )
    elif p2[0] == p0[0]:
        # print("(((2)(0))((1)))")
        corr = (
            pe.Obs(
                [
                    np.mean(
                        np.mean(dset[0][:, :, :, t2], axis=2)
                        * np.mean(dset[2][:, :, :, t0], axis=2),
                        axis=1,
                    )
                    * np.mean(dset[1][:, :, :, t1], axis=(1, 2))
                ],
                ["dt1p9_dt1p4"],
            )
            - VEV
        )
    elif p1[0] == p0[0]:
        # print("(((1)(0))((2)))")
        corr = (
            pe.Obs(
                [
                    np.mean(
                        np.mean(dset[1][:, :, :, t1], axis=2)
                        * np.mean(dset[0][:, :, :, t2], axis=2),
                        axis=1,
                    )
                    * np.mean(dset[2][:, :, :, t0], axis=(1, 2))
                ],
                ["dt1p9_dt1p4"],
            )
            - VEV
        )
    else:
        # print("(((2))((1))((0)))")
        corr = (
            pe.Obs(
                [
                    np.mean(dset[1][:, :, :, t1], axis=(1, 2))
                    * np.mean(dset[2][:, :, :, t0], axis=(1, 2))
                    * np.mean(dset[0][:, :, :, t2], axis=(1, 2))
                ],
                ["dt1p9_dt1p4"],
            )
            - VEV
        )
    corr.gm()
    return corr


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


def corr_3pt_3lvl_dt1p9(dset, t0, tau, ts):
    N0, N1, T = dset[0].shape
    t1 = (t0 + tau) % T
    t2 = (t0 + ts) % T
    if dset[0].ndim == 4:
        dset = (dset[0][:, :, 0, :], dset[1][:, :, 0, :])
    p2 = classify_region_dt1p9_dt1p4(t0)
    p1 = classify_region_dt1p9_dt1p4(t1)
    p0 = classify_region_dt1p9_dt1p4(t2)
    VEV = (
        pe.Obs([np.mean(dset[2][:, :, t0], axis=1)], ["dt1p9_dt1p4"])
        * corr_2pt_2lvl_dt1p9((dset[0], dset[1]), t1, ts - tau)
        + pe.Obs([np.mean(dset[1][:, :, t1], axis=1)], ["dt1p9_dt1p4"])
        * corr_2pt_2lvl_dt1p9((dset[0], dset[2]), t0, ts)
        + pe.Obs([np.mean(dset[0][:, :, t2], axis=1)], ["dt1p9_dt1p4"])
        * corr_2pt_2lvl_dt1p9((dset[1], dset[2]), t0, tau)
        + pe.Obs([np.mean(dset[2][:, :, t0], axis=1)], ["dt1p9_dt1p4"])
        * pe.Obs([np.mean(dset[1][:, :, t1], axis=1)], ["dt1p9_dt1p4"])
        * pe.Obs([np.mean(dset[0][:, :, t2], axis=1)], ["dt1p9_dt1p4"])
    )

    if p0[0] == p1[0] == p2[0] or p1[0] == -1:
        corr = (
            pe.Obs(
                [
                    np.mean(
                        dset[0][:, :, t2] * dset[1][:, :, t1] * dset[2][:, :, t0],
                        axis=1,
                    )
                ],
                ["dt1p9_dt1p4"],
            )
            - VEV
        )
    elif p0[0] != p1[0] == p2[0]:
        corr = (
            pe.Obs(
                [
                    np.mean(dset[0][:, :, t2], axis=1)
                    * np.mean(dset[1][:, :, t1] * dset[2][:, :, t0], axis=1)
                ],
                ["dt1p9_dt1p4"],
            )
            - VEV
        )
    elif p0[0] == p1[0] != p2[0]:
        corr = (
            pe.Obs(
                [
                    np.mean(dset[0][:, :, t2] * dset[1][:, :, t1], axis=1)
                    * np.mean(dset[2][:, :, t0], axis=1)
                ],
                ["dt1p9_dt1p4"],
            )
            - VEV
        )
    elif p0[0] != p1[0] != p2[0]:
        corr = (
            pe.Obs(
                [
                    np.mean(dset[0][:, :, t2], axis=1)
                    * np.mean(dset[1][:, :, t1], axis=1)
                    * np.mean(dset[2][:, :, t0], axis=1)
                ],
                ["dt1p9_dt1p4"],
            )
            - VEV
        )
    corr.gm()
    return corr


def corr_3pt_1lvl_dt1p9(dset, t0, tau, ts):
    N0, N1, T = dset[0].shape
    t1 = (t0 + tau) % T
    t2 = (t0 + ts) % T
    if dset[0].ndim == 4:
        dset = (dset[0][:, :, 0, :], dset[1][:, :, 0, :])
    VEV = (
        pe.Obs([np.mean(dset[2][:, :, t0], axis=1)], ["dt1p9_dt1p4"])
        * corr_2pt_1lvl_dt1p9((dset[0], dset[1]), t1, ts - tau)
        + pe.Obs([np.mean(dset[1][:, :, t1], axis=1)], ["dt1p9_dt1p4"])
        * corr_2pt_1lvl_dt1p9((dset[0], dset[2]), t0, ts)
        + pe.Obs([np.mean(dset[0][:, :, t2], axis=1)], ["dt1p9_dt1p4"])
        * corr_2pt_1lvl_dt1p9((dset[1], dset[2]), t0, tau)
        + pe.Obs([np.mean(dset[2][:, :, t0], axis=1)], ["dt1p9_dt1p4"])
        * pe.Obs([np.mean(dset[1][:, :, t1], axis=1)], ["dt1p9_dt1p4"])
        * pe.Obs([np.mean(dset[0][:, :, t2], axis=1)], ["dt1p9_dt1p4"])
    )

    corr = (
        pe.Obs(
            [
                np.mean(
                    dset[0][:, :, t2] * dset[1][:, :, t1] * dset[2][:, :, t0], axis=1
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
    N0, N1, N2, T = dset[0].shape
    t1 = (t0 + t) % T

    p1 = classify_region_dt1p19_dt1p4(t0)
    p0 = classify_region_dt1p19_dt1p4(t1)
    VEV = pe.Obs(
        [np.mean(dset[0][:, :, :, t1], axis=(1, 2))], ["dt1p19_dt1p4"]
    ) * pe.Obs([np.mean(dset[1][:, :, :, t0], axis=(1, 2))], ["dt1p19_dt1p4"])

    if np.all(p0 == p1):
        # (((01)))
        corr = (
            pe.Obs(
                [np.mean(dset[0][:, :, :, t1] * dset[1][:, :, :, t0], axis=(1, 2))],
                ["dt1p19_dt1p4"],
            )
            - VEV
        )
    elif p0[0] == p1[0]:
        # (((0)(1)))
        corr = (
            pe.Obs(
                [
                    np.mean(
                        np.mean(dset[0][:, :, :, t1], axis=2)
                        * np.mean(dset[1][:, :, :, t0], axis=2),
                        axis=1,
                    )
                ],
                ["dt1p19_dt1p4"],
            )
            - VEV
        )
    else:
        # (((0))((1)))
        corr = (
            pe.Obs(
                [
                    np.mean(dset[0][:, :, :, t1], axis=(1, 2))
                    * np.mean(dset[1][:, :, :, t0], axis=(1, 2))
                ],
                ["dt1p19_dt1p4"],
            )
            - VEV
        )
    corr.gm()
    return corr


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


def corr_2pt_2lvl_dt1p19(dset, t0, t):
    T = dset[0].shape[-1]
    t1 = (t0 + t) % T
    if dset[0].ndim == 4:
        dset = (dset[0][:, :, 0, :], dset[1][:, :, 0, :])
    p1 = classify_region_dt1p19_dt1p4(t0)
    p0 = classify_region_dt1p19_dt1p4(t1)
    VEV = pe.Obs([np.mean(dset[0][:, :, t1], axis=1)], ["dt1p19_dt1p4"]) * pe.Obs(
        [np.mean(dset[1][:, :, t0], axis=1)], ["dt1p19_dt1p4"]
    )

    if p0[0] == p1[0] or np.any([p0[0], p1[0]] == -1):
        # ((01))
        corr = (
            pe.Obs(
                [np.mean(dset[0][:, :, t1] * dset[1][:, :, t0], axis=1)],
                ["dt1p19_dt1p4"],
            )
            - VEV
        )
    else:
        # ((0)(1))
        corr = (
            pe.Obs(
                [
                    np.mean(dset[0][:, :, t1], axis=1)
                    * np.mean(dset[1][:, :, t0], axis=1)
                ],
                ["dt1p19_dt1p4"],
            )
            - VEV
        )
    corr.gm()
    return corr


def corr_2pt_1lvl_dt1p19(dset, t0, t):
    N0, N1, T = dset[0].shape
    t1 = (t0 + t) % T
    if dset[0].ndim == 4:
        dset = (dset[0][:, :, 0, :], dset[1][:, :, 0, :])
    VEV = pe.Obs([np.mean(dset[0][:, :, t1], axis=1)], ["dt1p19_dt1p4"]) * pe.Obs(
        [np.mean(dset[1][:, :, t0], axis=1)], ["dt1p19_dt1p4"]
    )

    corr = (
        pe.Obs(
            [np.mean(dset[0][:, :, t1] * dset[1][:, :, t0], axis=1)],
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
    N0, N1, N2, T = dset[0].shape
    t1 = (t0 + tau) % T
    t2 = (t0 + ts) % T

    p2 = classify_region_dt1p19_dt1p4(t0)
    p1 = classify_region_dt1p19_dt1p4(t1)
    p0 = classify_region_dt1p19_dt1p4(t2)
    VEV = (
        pe.Obs([np.mean(dset[2][:, :, :, t0], axis=(1, 2))], ["dt1p19_dt1p4"])
        * corr_2pt_2lvl_dt1p19_dt1p4((dset[0], dset[1]), t1, ts - tau)
        + pe.Obs([np.mean(dset[1][:, :, :, t1], axis=(1, 2))], ["dt1p19_dt1p4"])
        * corr_2pt_2lvl_dt1p19_dt1p4((dset[0], dset[2]), t0, ts)
        + pe.Obs([np.mean(dset[0][:, :, :, t2], axis=(1, 2))], ["dt1p19_dt1p4"])
        * corr_2pt_2lvl_dt1p19_dt1p4((dset[1], dset[2]), t0, tau)
        + pe.Obs([np.mean(dset[2][:, :, :, t0], axis=(1, 2))], ["dt1p19_dt1p4"])
        * pe.Obs([np.mean(dset[1][:, :, :, t1], axis=(1, 2))], ["dt1p19_dt1p4"])
        * pe.Obs([np.mean(dset[0][:, :, :, t2], axis=(1, 2))], ["dt1p19_dt1p4"])
    )

    # one level algorithm
    if (
        (np.all(p2 == p1) and np.all(p2 == p0))
        or (np.all(p1 == [-1, -1]))
        or (p1[1] == -1 and p2[0] == p0[0] and p2[0] == p1[0])
    ):
        # if (all are in same lvl3 region) or (EMT on lvl2 boundary) or (all in same level 2 region and EMT on lvl3 boundary)
        # print(t0+tau, "(((210)))")
        corr = (
            pe.Obs(
                [
                    np.mean(
                        dset[0][:, :, :, t2]
                        * dset[1][:, :, :, t1]
                        * dset[2][:, :, :, t0],
                        axis=(1, 2),
                    )
                ],
                ["dt1p19_dt1p4"],
            )
            - VEV
        )
    elif np.all(p2 == p1) and (p0[0] == p2[0]):
        # print("(((21)(0)))")
        corr = (
            pe.Obs(
                [
                    np.mean(
                        np.mean(dset[2][:, :, :, t0] * dset[1][:, :, :, t1], axis=2)
                        * np.mean(dset[0][:, :, :, t2], axis=2),
                        axis=1,
                    )
                ],
                ["dt1p19_dt1p4"],
            )
            - VEV
        )
    elif np.all(p2 == p0) and (p1[0] == p2[0]):
        # print("(((20)(1)))")
        corr = (
            pe.Obs(
                [
                    np.mean(
                        np.mean(dset[0][:, :, :, t2] * dset[2][:, :, :, t0], axis=2)
                        * np.mean(dset[1][:, :, :, t1], axis=2),
                        axis=1,
                    )
                ],
                ["dt1p19_dt1p4"],
            )
            - VEV
        )
    elif np.all(p1 == p0) and (p1[0] == p2[0]):
        # print("(((10)(2)))")
        corr = (
            pe.Obs(
                [
                    np.mean(
                        np.mean(dset[1][:, :, :, t1] * dset[0][:, :, :, t2], axis=2)
                        * np.mean(dset[2][:, :, :, t0], axis=2),
                        axis=1,
                    )
                ],
                ["dt1p19_dt1p4"],
            )
            - VEV
        )
    elif np.all(p2 == p1) or (p2[0] == p1[0] and p1[1] == -1):
        # print("(((21))((0)))")
        corr = (
            pe.Obs(
                [
                    np.mean(dset[2][:, :, :, t0] * dset[1][:, :, :, t1], axis=(1, 2))
                    * np.mean(dset[0][:, :, :, t2], axis=(1, 2))
                ],
                ["dt1p19_dt1p4"],
            )
            - VEV
        )
    elif np.all(p2 == p0):
        # print("(((20))((1)))")
        corr = (
            pe.Obs(
                [
                    np.mean(dset[0][:, :, :, t2] * dset[2][:, :, :, t0], axis=(1, 2))
                    * np.mean(dset[1][:, :, :, t1], axis=(1, 2))
                ],
                ["dt1p19_dt1p4"],
            )
            - VEV
        )
    elif np.all(p1 == p0) or (p0[0] == p1[0] and p1[1] == -1):
        # print("(((10))((2)))")
        corr = (
            pe.Obs(
                [
                    np.mean(dset[1][:, :, :, t1] * dset[0][:, :, :, t2], axis=(1, 2))
                    * np.mean(dset[2][:, :, :, t0], axis=(1, 2))
                ],
                ["dt1p19_dt1p4"],
            )
            - VEV
        )
    elif p2[0] == p1[0]:
        # print("(((2)(1))((0)))")
        corr = (
            pe.Obs(
                [
                    np.mean(
                        np.mean(dset[2][:, :, :, t0], axis=2)
                        * np.mean(dset[1][:, :, :, t1], axis=2),
                        axis=1,
                    )
                    * np.mean(dset[0][:, :, :, t2], axis=(1, 2))
                ],
                ["dt1p19_dt1p4"],
            )
            - VEV
        )
    elif p2[0] == p0[0]:
        # print("(((2)(0))((1)))")
        corr = (
            pe.Obs(
                [
                    np.mean(
                        np.mean(dset[0][:, :, :, t2], axis=2)
                        * np.mean(dset[2][:, :, :, t0], axis=2),
                        axis=1,
                    )
                    * np.mean(dset[1][:, :, :, t1], axis=(1, 2))
                ],
                ["dt1p19_dt1p4"],
            )
            - VEV
        )
    elif p1[0] == p0[0]:
        # print("(((1)(0))((2)))")
        corr = (
            pe.Obs(
                [
                    np.mean(
                        np.mean(dset[1][:, :, :, t1], axis=2)
                        * np.mean(dset[0][:, :, :, t2], axis=2),
                        axis=1,
                    )
                    * np.mean(dset[2][:, :, :, t0], axis=(1, 2))
                ],
                ["dt1p19_dt1p4"],
            )
            - VEV
        )
    else:
        # print("(((2))((1))((0)))")
        corr = (
            pe.Obs(
                [
                    np.mean(dset[1][:, :, :, t1], axis=(1, 2))
                    * np.mean(dset[2][:, :, :, t0], axis=(1, 2))
                    * np.mean(dset[0][:, :, :, t2], axis=(1, 2))
                ],
                ["dt1p19_dt1p4"],
            )
            - VEV
        )
    corr.gm()
    return corr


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


def corr_3pt_3lvl_dt1p19(dset, t0, tau, ts):
    N0, N1, T = dset[0].shape
    t1 = (t0 + tau) % T
    t2 = (t0 + ts) % T
    if dset[0].ndim == 4:
        dset = (dset[0][:, :, 0, :], dset[1][:, :, 0, :])
    p2 = classify_region_dt1p19_dt1p4(t0)
    p1 = classify_region_dt1p19_dt1p4(t1)
    p0 = classify_region_dt1p19_dt1p4(t2)
    VEV = (
        pe.Obs([np.mean(dset[2][:, :, t0], axis=1)], ["dt1p19_dt1p4"])
        * corr_2pt_2lvl_dt1p19((dset[0], dset[1]), t1, ts - tau)
        + pe.Obs([np.mean(dset[1][:, :, t1], axis=1)], ["dt1p19_dt1p4"])
        * corr_2pt_2lvl_dt1p19((dset[0], dset[2]), t0, ts)
        + pe.Obs([np.mean(dset[0][:, :, t2], axis=1)], ["dt1p19_dt1p4"])
        * corr_2pt_2lvl_dt1p19((dset[1], dset[2]), t0, tau)
        + pe.Obs([np.mean(dset[2][:, :, t0], axis=1)], ["dt1p19_dt1p4"])
        * pe.Obs([np.mean(dset[1][:, :, t1], axis=1)], ["dt1p19_dt1p4"])
        * pe.Obs([np.mean(dset[0][:, :, t2], axis=1)], ["dt1p19_dt1p4"])
    )

    if p0[0] == p1[0] == p2[0] or p1[0] == -1:
        corr = (
            pe.Obs(
                [
                    np.mean(
                        dset[0][:, :, t2] * dset[1][:, :, t1] * dset[2][:, :, t0],
                        axis=1,
                    )
                ],
                ["dt1p19_dt1p4"],
            )
            - VEV
        )
    elif p0[0] != p1[0] == p2[0]:
        corr = (
            pe.Obs(
                [
                    np.mean(dset[0][:, :, t2], axis=1)
                    * np.mean(dset[1][:, :, t1] * dset[2][:, :, t0], axis=1)
                ],
                ["dt1p19_dt1p4"],
            )
            - VEV
        )
    elif p0[0] == p1[0] != p2[0]:
        corr = (
            pe.Obs(
                [
                    np.mean(dset[0][:, :, t2] * dset[1][:, :, t1], axis=1)
                    * np.mean(dset[2][:, :, t0], axis=1)
                ],
                ["dt1p19_dt1p4"],
            )
            - VEV
        )
    elif p0[0] != p1[0] != p2[0]:
        corr = (
            pe.Obs(
                [
                    np.mean(dset[0][:, :, t2], axis=1)
                    * np.mean(dset[1][:, :, t1], axis=1)
                    * np.mean(dset[2][:, :, t0], axis=1)
                ],
                ["dt1p19_dt1p4"],
            )
            - VEV
        )
    corr.gm()
    return corr


def corr_3pt_1lvl_dt1p19(dset, t0, tau, ts):
    N0, N1, T = dset[0].shape
    t1 = (t0 + tau) % T
    t2 = (t0 + ts) % T
    if dset[0].ndim == 4:
        dset = (dset[0][:, :, 0, :], dset[1][:, :, 0, :])
    VEV = (
        pe.Obs([np.mean(dset[2][:, :, t0], axis=1)], ["dt1p19_dt1p4"])
        * corr_2pt_1lvl_dt1p19((dset[0], dset[1]), t1, ts - tau)
        + pe.Obs([np.mean(dset[1][:, :, t1], axis=1)], ["dt1p19_dt1p4"])
        * corr_2pt_1lvl_dt1p19((dset[0], dset[2]), t0, ts)
        + pe.Obs([np.mean(dset[0][:, :, t2], axis=1)], ["dt1p19_dt1p4"])
        * corr_2pt_1lvl_dt1p19((dset[1], dset[2]), t0, tau)
        + pe.Obs([np.mean(dset[2][:, :, t0], axis=1)], ["dt1p19_dt1p4"])
        * pe.Obs([np.mean(dset[1][:, :, t1], axis=1)], ["dt1p19_dt1p4"])
        * pe.Obs([np.mean(dset[0][:, :, t2], axis=1)], ["dt1p19_dt1p4"])
    )

    corr = (
        pe.Obs(
            [
                np.mean(
                    dset[0][:, :, t2] * dset[1][:, :, t1] * dset[2][:, :, t0], axis=1
                )
            ],
            ["dt1p19_dt1p4"],
        )
        - VEV
    )
    corr.gm()
    return corr
