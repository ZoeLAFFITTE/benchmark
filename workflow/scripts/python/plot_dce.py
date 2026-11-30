import os
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import slam.io as sio
import slam.plot as splt
import utils


if __name__ == "__main__":

    # ============================================================
    # 1. Load data
    # ============================================================

    white_mesh = sio.load_mesh(snakemake.input.white_gii)

    dpf_star = sio.load_texture(
        snakemake.input.dpf_white_gii
    ).darray[0]

    basins = sio.load_texture(
        snakemake.input.basins_white_gii
    ).darray[0]

    df_dce = pd.read_csv(
        snakemake.input.dce_tsv,
        sep="\t"
    )

    sub = str(snakemake.wildcards.sub).strip()
    test = str(snakemake.wildcards.test).strip()
    side = str(snakemake.wildcards.side).strip()

    level = 4

    # ============================================================
    # 2. Clean and filter DCE dataframe
    # ============================================================

    for col in ["n_endpoints", "basin", "dpf_threshold"]:
        df_dce[col] = pd.to_numeric(df_dce[col], errors="coerce")

    for col in ["subject", "side", "test"]:
        df_dce[col] = df_dce[col].astype(str).str.strip()

    df_dce = df_dce[
        (df_dce["subject"] == sub)
        & (df_dce["side"] == side)
        & (df_dce["test"] == test)
        & (df_dce["n_endpoints"] == level)
    ].copy()

    if df_dce.empty:
        raise ValueError(
            f"No DCE results for subject={sub}, "
            f"side={side}, test={test}, level={level}"
        )

    print("Filtered DCE results:")
    print(
        df_dce[
            ["subject", "side", "test", "basin",
             "n_endpoints", "dpf_threshold"]
        ]
    )

    # ============================================================
    # 3. Check DPF thresholds
    #    One threshold per basin, independent of level
    # ============================================================

    threshold_per_basin = (
        df_dce.groupby("basin")["dpf_threshold"]
        .agg(["first", "nunique"])
    )

    if (threshold_per_basin["nunique"] > 1).any():
        raise ValueError(
            "Different DPF thresholds found for the same basin."
        )

    # Keys come back as floats from the groupby: cast to int
    # so they can be compared with the `basins` texture labels.
    threshold_per_basin = {
        int(basin): float(thr)
        for basin, thr in threshold_per_basin["first"].items()
    }

    # ============================================================
    # 4. Collect endpoints and their basin labels
    # ============================================================

    all_endpoints = []
    all_labels = []

    for _, row in df_dce.iterrows():

        basin_label = int(row["basin"])

        raw = str(row["idx_endpoints"]).strip()
        if not raw:
            continue

        # np.fromstring is deprecated: parse the comma-separated
        # list explicitly.
        endpoints = np.array(
            [int(v) for v in raw.split(",") if v != ""],
            dtype=int,
        )

        if endpoints.size == 0:
            continue

        all_endpoints.append(endpoints)
        all_labels.append(
            np.full(endpoints.size, basin_label, dtype=int)
        )

        print(
            f"Basin {basin_label}: "
            f"{len(endpoints)} endpoints"
        )

    if not all_endpoints:
        raise ValueError("No endpoints found in DCE results.")

    all_endpoints = np.concatenate(all_endpoints)
    all_labels = np.concatenate(all_labels)

    # ============================================================
    # 5. Check endpoint indices
    # ============================================================

    n_vertices = len(white_mesh.vertices)

    if np.any(all_endpoints < 0) or np.any(all_endpoints >= n_vertices):
        raise ValueError(
            "Some endpoint indices are outside the mesh."
        )

    # ============================================================
    # 6. Endpoint coordinates
    # ============================================================

    pts = white_mesh.vertices[all_endpoints]

    # ============================================================
    # 7. Compute boundaries for all basins
    #    Each basin uses its own DPF threshold
    # ============================================================

    boundary_tex = np.zeros(n_vertices, dtype=int)

    for label, threshold in threshold_per_basin.items():

        if label == 0:
            continue

        # Région initiale du bassin
        indices = np.flatnonzero(basins == label)

        if len(indices) < 3:
            continue

        # Adaptation de la région au DPF
        indices = indices[dpf_star[indices] >= threshold]

        # Reconstruction du masque binaire filtré
        region = np.zeros(n_vertices, dtype=bool)
        region[indices] = True

        # Extraction de la bordure.
        # get_basin_borders renvoie un tableau d'indices de sommets
        # (cf. compute_dce.py), pas un masque binaire.
        boundary = utils.get_basin_borders(white_mesh, indices)

        if len(boundary) == 0:
            continue

        boundary_tex[boundary] = 1

        print(
            f"Basin {label}: "
            f"DPF threshold = {threshold:.4f}, "
            f"boundary vertices = {len(boundary)}"
        )

    # ============================================================
    # 8. Plot mesh and boundaries
    # ============================================================

    plot = splt.plot_mesh(
        {
            "vertices": white_mesh.vertices,
            "faces": white_mesh.faces,
        },
        {
            "values": boundary_tex,
            "mode": "vertex",
        },
        {
            "template": None,
            "colorscale": [
                [0, "white"],
                [0.5, "white"],
                [0.5, "black"],
                [1, "black"],
            ],
        },
        caption=False,
    )

    # ============================================================
    # 9. Add mesh edges
    # ============================================================

    edge_vertices = white_mesh.vertices[
        white_mesh.edges_unique
    ]

    coords = np.full(
        (len(edge_vertices), 3, 3),
        np.nan
    )

    coords[:, :2, :] = edge_vertices

    plot.add_trace(
        go.Scatter3d(
            x=coords[:, :, 0].ravel(),
            y=coords[:, :, 1].ravel(),
            z=coords[:, :, 2].ravel(),
            mode="lines",
            line={
                "color": "black",
                "width": 1,
            },
            showlegend=False,
        )
    )

    # ============================================================
    # 10. Add endpoints with one color per basin
    # ============================================================
    # Displace endpoints along vertex normals
    pts = pts + 0.3 * white_mesh.vertex_normals[all_endpoints]

    colors = px.colors.qualitative.Dark24

    for i, basin_label in enumerate(np.unique(all_labels)):

        mask = all_labels == basin_label

        plot.add_trace(
            go.Scatter3d(
                x=pts[mask, 0],
                y=pts[mask, 1],
                z=pts[mask, 2],
                mode="markers",
                marker={
                    "size": 2,
                    "color": colors[i % len(colors)],
                },
                name=f"Basin {int(basin_label)}",
                legendgroup=f"basin_{basin_label}",
                showlegend=True,
            )
        )

    # ============================================================
    # 11. Save HTML plot
    # ============================================================

    plot.write_html(snakemake.output.dce_plot)

    print(
        f"DCE plot saved: {snakemake.output.dce_plot}"
    )