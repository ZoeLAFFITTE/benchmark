#!/usr/bin/env python
"""
Compute bidirectional Hausdorff, mean nearest-neighbor, and 95th percentile
distances for each fundus within reproducible basins between the test and
retest spherical registration surfaces of a subject, using Cachia, Trace,
and Mindboggle sulcal extraction methods.
"""

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
import slam.io as sio
from itertools import combinations
from scipy.spatial import cKDTree
import sys
import re

def parse_method_path(method_path):
    """
    'SFG/d0.15_l0.1' -> ('SFG', 0.15, 0.1)
    'Trace'          -> ('Trace', nan, nan)
    """
    family = method_path.split("/")[0]
    match = re.search(r"d(\d+\.\d+)_l(\d+\.\d+)", method_path)
    if match:
        return family, float(match.group(1)), float(match.group(2))
    return family, np.nan, np.nan


# def hausdorff_distance(set_sense, set_antisense, metric="euclidean"):
#     """
#     Compute bidirectional Hausdorff, mean nearest-neighbor, and 95th percentile
#     distances between two sets of points.

#     Parameters
#     ----------
#     set_sense : numpy.ndarray
#         Coordinates of the points in the first set.
#     set_antisense : numpy.ndarray
#         Coordinates of the points in the second set.
#     metric : str, optional
#         Distance metric used to compute pairwise distances.

#     Returns
#     -------
#     hausdorff : float
#         Bidirectional Hausdorff distance between the two sets of points.
#     mean_distance : float
#         Mean bidirectional nearest-neighbor distance between the two sets.
#     p95_distance : float
#         95th percentile of the bidirectional nearest-neighbor distances.
#     """
#     dists = cdist(set_sense, set_antisense, metric=metric)

#     # Nearest-neighbor distance from A to B.
#     min_distances_sense = np.min(dists, axis=1)

#     # Nearest-neighbor distance from B to A.
#     min_distances_antisense = np.min(dists, axis=0)

#     all_min_distances = np.concatenate([min_distances_sense,
#         min_distances_antisense])

#     hausdorff = np.max(all_min_distances)
#     mean_distance = np.mean(all_min_distances)
#     p95_distance = np.percentile(all_min_distances, 95)

#     return hausdorff, mean_distance, p95_distance

def hausdorff_distance(set_sense, set_antisense):
    """
    Compute bidirectional Hausdorff, mean nearest-neighbor, and 95th percentile
    distances between two sets of points.

    Parameters
    ----------
    set_sense : numpy.ndarray
        Coordinates of the points in the first set.
    set_antisense : numpy.ndarray
        Coordinates of the points in the second set.
    metric : str, optional
        Distance metric used to compute pairwise distances.

    Returns
    -------
    hausdorff : float
        Bidirectional Hausdorff distance between the two sets of points.
    mean_distance : float
        Mean bidirectional nearest-neighbor distance between the two sets.
    p95_distance : float
        95th percentile of the bidirectional nearest-neighbor distances.
    """
    tree_sense = cKDTree(set_sense)
    tree_antisense = cKDTree(set_antisense)

    min_distances_sense = tree_antisense.query(
        set_sense,
        k=1,
    )[0]

    min_distances_antisense = tree_sense.query(
        set_antisense,
        k=1,
    )[0]

    all_min_distances = np.concatenate(
        [min_distances_sense, min_distances_antisense]
    )

    hausdorff = np.max(all_min_distances)
    mean_distance = np.mean(all_min_distances)
    p95_distance = np.percentile(all_min_distances, 95)

    return hausdorff, mean_distance, p95_distance


def compute_sulci_hausdorff(
    test_texture,
    retest_texture,
    mesh_test,
    mesh_retest,
    df_overlap,
    subject_id,
    side,
    session_test,
    session_retest,
):
    """
    (docstring inchangée, ajouter :)
    session_test, session_retest : str
        Session names, used to build the column names (label_<session>, n_<session>).
    """

    col_test = f"label_{session_test}"
    col_retest = f"label_{session_retest}"

    results = []

    for label_test, label_retest in df_overlap[
        [col_test, col_retest]
    ].itertuples(index=False, name=None):

        test_mask = test_texture == label_test
        retest_mask = retest_texture == label_retest

        test_points = mesh_test.vertices[test_mask]
        retest_points = mesh_retest.vertices[retest_mask]

        hausdorff = mean_nn = p95_nn = np.nan

        if len(test_points) > 0 and len(retest_points) > 0:
            hausdorff, mean_nn, p95_nn = hausdorff_distance(
                test_points,
                retest_points,
            )

        results.append(
            {
                "subject": subject_id,
                "side": side,
                col_test: int(label_test),
                col_retest: int(label_retest),
                f"n_{session_test}": int(test_mask.sum()),
                f"n_{session_retest}": int(retest_mask.sum()),
                "hausdorff": hausdorff,
                "mean_nn": mean_nn,
                "p95_nn": p95_nn,
            }
        )

    return pd.DataFrame(results)


def compute_intermethod_hausdorff(
    texture_1,
    texture_2,
    mesh,
    labels,
):
    """
    Compute bidirectional distances between fundi from two methods
    within the same reproducible basins.
    """

    results = []

    for label in labels:

        mask_1 = texture_1 == label
        mask_2 = texture_2 == label

        points_1 = mesh.vertices[mask_1]
        points_2 = mesh.vertices[mask_2]

        if len(points_1) == 0 or len(points_2) == 0:
            continue

        hausdorff, mean_distance, p95_distance = hausdorff_distance(
            points_1,
            points_2,
        )

        results.append(
            {
                "basin_label": int(label),
                "hausdorff": hausdorff,
                "mean_nn": mean_distance,
                "p95_nn": p95_distance,
            }
        )

    return results


sys.stderr = sys.stdout = open(snakemake.log[0], "w")

# Sessions (dérivées de la config, plus rien en dur)
session_test = snakemake.params.session_test
session_retest = snakemake.params.session_retest

# Load basin matching table
df_matches = pd.read_csv(snakemake.input.match_tsv, sep="\t")
df_matches["overlap"] = df_matches["overlap"].astype(float)

df_reproducible = df_matches[
    df_matches["overlap"] >= snakemake.params.thr_basins
]

# Load spherical registration meshes
sphere_reg_test = sio.load_mesh(snakemake.input.sphere_reg_test_gii)
sphere_reg_retest = sio.load_mesh(snakemake.input.sphere_reg_retest_gii)

# Load labeled sulcal skeletons
texture_test = sio.load_texture(
    snakemake.input.skeletons_labeled_test
).darray[0]

texture_retest = sio.load_texture(
    snakemake.input.skeletons_labeled_retest
).darray[0]

# Subject and hemisphere
subject = snakemake.wildcards.sub
side = snakemake.wildcards.side

# Compute test-retest distances
results = compute_sulci_hausdorff(
    texture_test,
    texture_retest,
    sphere_reg_test,
    sphere_reg_retest,
    df_reproducible,
    subject,
    side,
    session_test,
    session_retest,
)

# Méthode : famille, chemin complet et seuils (NaN hors SFG)
method_path = snakemake.wildcards.method_path
family, sdist, slen = parse_method_path(method_path)

results["method"] = family
results["method_path"] = method_path
results["sdist"] = sdist
results["slen"] = slen

RESULT_COLS = [
    "subject",
    "side",
    "method",
    "method_path",
    "sdist",
    "slen",
    f"label_{session_test}",
    f"label_{session_retest}",
    f"n_{session_test}",
    f"n_{session_retest}",
    "hausdorff",
    "mean_nn",
    "p95_nn",
]

results = results.reindex(columns=RESULT_COLS)

results.to_csv(
    snakemake.output.results_tsv,
    sep="\t",
    index=False,
)