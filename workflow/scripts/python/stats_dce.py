import numpy as np
import pandas as pd
import networkx as nx
import trimesh
import potpourri3d as pp3d
import slam.io as sio
import slam.vertex_voronoi as svv
import utils



def build_submesh(mesh, indices, pro=False):
    """
    Construit un sous-maillage à partir d'une sélection de vertices.

    Retourne :
        submesh : sous-maillage trimesh
        G       : graphe pondéré du sous-maillage
        area    : aires de Voronoï des vertices
        g2l     : mapping global -> local
        l2g     : mapping local -> global
        solver  : solveur Heat Method
    """

    indices = np.asarray(indices, dtype=int)

    # Mapping global -> local
    g2l = np.full(len(mesh.vertices), -1, dtype=int)
    g2l[indices] = np.arange(len(indices))

    # Extraction des vertices
    vertices = mesh.vertices[indices]

    # Conservation uniquement des faces entièrement incluses
    faces = [
        [g2l[v] for v in face]
        for face in mesh.faces
        if np.all(g2l[face] >= 0)
    ]

    faces = np.asarray(faces, dtype=int)

    submesh = trimesh.Trimesh(
        vertices=vertices,
        faces=faces,
        process=pro
    )

    # Mapping local -> global
    l2g = indices.copy()

    # Aires de Voronoï
    area = svv.vertex_voronoi(submesh).ravel()

    # Graphe pondéré
    edges = submesh.edges_unique

    weights = np.linalg.norm(
        submesh.vertices[edges[:, 0]] -
        submesh.vertices[edges[:, 1]],
        axis=1
    )

    G = nx.Graph()
    G.add_weighted_edges_from(
        zip(edges[:, 0], edges[:, 1], weights)
    )

    # Solveur Heat Method
    solver = pp3d.MeshHeatMethodDistanceSolver(
        np.asarray(submesh.vertices, dtype=np.float64),
        np.asarray(submesh.faces, dtype=np.int32)
    )

    return submesh, G, area, g2l, l2g, solver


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


def _face_components(adj, face_mask, n_faces):
    """Composantes connexes (par arête partagée) des faces sélectionnées."""
    keep = face_mask[adj[:, 0]] & face_mask[adj[:, 1]]

    G = nx.Graph()
    G.add_nodes_from(np.flatnonzero(face_mask))
    G.add_edges_from(adj[keep])

    lab = np.full(n_faces, -1, dtype=int)
    for k, comp in enumerate(nx.connected_components(G)):
        lab[list(comp)] = k
    return lab


def clean_region(mesh, region):
    """
    À partir d'un masque de sommets `region` :
    1. garde la plus grande composante connexe de faces,
    2. remplit les trous internes (composantes du complémentaire autres que la plus grande).
    Retourne un nouveau masque de sommets, ou None si région vide.
    """
    faces = mesh.faces
    adj = mesh.face_adjacency
    n_faces = len(faces)

    inside = region[faces].all(axis=1)
    if not inside.any():
        return None

    # 1. plus grande composante du bassin
    lab = _face_components(adj, inside, n_faces)
    ids, counts = np.unique(lab[inside], return_counts=True)
    inside = inside & (lab == ids[counts.argmax()])

    # 2. trous : le complémentaire a une grande composante ("dehors"),
    #    toutes les autres sont des trous à rattacher au bassin
    outside = ~inside
    lab_o = _face_components(adj, outside, n_faces)
    ids, counts = np.unique(lab_o[outside], return_counts=True)
    if len(ids) > 1:
        inside = ~(outside & (lab_o == ids[counts.argmax()]))

    new_region = np.zeros(len(mesh.vertices), dtype=bool)
    new_region[np.unique(faces[inside])] = True
    return new_region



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

        if label <= 0:
            continue

        print(f"LABEL: {label}")

        # Même région que dans compute_dce et basins_stats
        threshold = float(df_b["dpf_threshold"].iloc[0])

        region = (basins == label) & (dpf_star >= threshold)
        region = clean_region(white_mesh, region)

        if region is None:
            continue

        # Indices globaux des vertices sélectionnés
        indices = np.flatnonzero(region)

        if len(indices) < 3:
            continue

        # Construction du sous-maillage
        basin, G, area, g2l, l2g, solver = build_submesh(
            white_mesh,
            indices
        )

        total_area = area.sum()

        print(
            f"Basin {label}: "
            f"{len(basin.vertices)} vertices, "
            f"{len(basin.faces)} faces, "
            f"area = {total_area:.3f}"
        )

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