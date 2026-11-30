import numpy as np
import pandas as pd
import networkx as nx
import potpourri3d as pp3d
import slam.io as sio
import slam.vertex_voronoi as svv
from slam.mesh import Mesh
import utils


def build_submesh(vertices, faces, region):
    """Sous-maillage du bassin (indices locaux) : graphe, aire de Voronoï,
    table global -> local, solveur heat method (identique à compute_dce)."""
    f = faces[region[faces].all(axis=1)]
    used = np.unique(f)
    g2l = np.full(len(vertices), -1, dtype=int)
    g2l[used] = np.arange(len(used))

    mesh = Mesh(vertices=vertices[used], faces=g2l[f], process=False)
    area = svv.vertex_voronoi(mesh).ravel()

    e = mesh.edges_unique
    w = np.linalg.norm(mesh.vertices[e[:, 0]] - mesh.vertices[e[:, 1]], axis=1)
    G = nx.Graph()
    G.add_weighted_edges_from(zip(e[:, 0].tolist(), e[:, 1].tolist(), w.tolist()))

    solver = pp3d.MeshHeatMethodDistanceSolver(
        np.asarray(mesh.vertices, dtype=np.float64),
        np.asarray(mesh.faces, dtype=np.int32),
    )
    return G, area, g2l, solver


def get_path(G, solver, u, v, dist_cache, path_cache):
    """Chemin u -> v dont le coût vaut la distance heat method d_u(v)
    (poids d'arête = |d_u(a) - d_u(b)|)."""
    key = (u, v)
    if key in path_cache:
        return path_cache[key]

    if u not in dist_cache:
        dist_cache[u] = solver.compute_distance(int(u))
    d = dist_cache[u]

    try:
        _, path = nx.single_source_dijkstra(
            G, u, target=v,
            weight=lambda a, b, attr: abs(d[a] - d[b]) + 1e-12,
        )
    except nx.NetworkXNoPath:
        path = None

    path_cache[key] = path
    return path


def lost_area(G, solver, area, total_area, endpoints, border_set,
              dist_cache, path_cache):
    loop = set()
    k = len(endpoints)
    for i in range(k):
        u, v = int(endpoints[i]), int(endpoints[(i + 1) % k])
        if u == v:
            continue
        p = get_path(G, solver, u, v, dist_cache, path_cache)
        if p is not None:
            loop.update(p)

    if not loop:
        return np.nan, np.nan

    H = G.subgraph(set(G.nodes) - loop)
    lost = set()
    for comp in nx.connected_components(H):
        if comp & border_set:
            lost |= comp

    lost = np.fromiter(lost, dtype=int)
    return 100.0 * area[lost].sum() / total_area, len(lost)


if __name__ == "__main__":

    white_mesh = sio.load_mesh(snakemake.input.white_gii)
    dpf_star = sio.load_texture(snakemake.input.dpf_white_gii).darray[0]
    basins = sio.load_texture(snakemake.input.basins_white_gii).darray[0]
    df_dce = pd.read_csv(snakemake.input.dce_tsv, sep="\t")

    sub = str(snakemake.wildcards.sub).strip()
    test = str(snakemake.wildcards.test).strip()
    side = str(snakemake.wildcards.side).strip()

    vertices = np.asarray(white_mesh.vertices, dtype=np.float64)
    faces = np.asarray(white_mesh.faces, dtype=np.int32)

    for col in ["subject", "side", "test"]:
        df_dce[col] = df_dce[col].astype(str).str.strip()
    df_dce = df_dce[
        (df_dce["subject"] == sub)
        & (df_dce["side"] == side)
        & (df_dce["test"] == test)
    ]

    results = []

    for label, df_b in df_dce.groupby("basin"):
        label = int(label)

        # Même région que dans compute_dce
        threshold = float(df_b["dpf_threshold"].iloc[0])
        region = (basins == label) & (dpf_star >= threshold)
        indices = np.flatnonzero(region)
        if len(indices) < 3:
            continue

        G, area, g2l, solver = build_submesh(vertices, faces, region)
        total_area = area.sum()

        border = g2l[utils.get_basin_borders(white_mesh, indices)]
        border_set = set(border[border >= 0].tolist())
        dist_cache, path_cache = {}, {}

        print(f"Bassin {label}: {len(indices)} sommets, "
              f"aire = {total_area:.2f}, {len(df_b)} niveaux")

        for _, row in df_b.iterrows():
            endpoints = g2l[np.array(row["idx_endpoints"].split(","), dtype=int)]
            endpoints = endpoints[endpoints >= 0]
            if endpoints.size < 3:
                continue

            pct_lost, n_lost = lost_area(
                G, solver, area, total_area, endpoints, border_set,
                dist_cache, path_cache
            )

            results.append({
                "method": "DCE",
                "subject": sub,
                "side": side,
                "test": test,
                "basin": label,
                "dpf_threshold": threshold,
                "n_region": len(indices),
                "n_endpoints": int(endpoints.size),
                "area_lost_pct": pct_lost,
                "n_region_lost": n_lost,
            })

    pd.DataFrame(results).to_csv(snakemake.output.results_tsv, sep="\t", index=False)