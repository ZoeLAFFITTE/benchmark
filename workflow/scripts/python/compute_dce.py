import os
import networkx as nx
import numpy as np
import pandas as pd
import utils
import potpourri3d as pp3d
import plotly.graph_objects as go
import slam.io as sio
import slam.texture as stex
import slam.plot as splt


def build_graph(vertices, faces, region):
    """Arêtes du maillage entre sommets de l'objet (sert UNIQUEMENT aux distances)."""
    e = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    e = e[region[e].all(1)]
    w = np.linalg.norm(vertices[e[:, 0]] - vertices[e[:, 1]], axis=1)
    G = nx.Graph()
    G.add_weighted_edges_from(zip(e[:, 0].tolist(), e[:, 1].tolist(), w.tolist()))
    return G


def order_border(vertices, G, border, rng):
    """
    Ordonne TOUS les sommets de bordure en un seul contour.
    Départ aléatoire, puis de proche en proche : on suit d'abord les voisins
    du maillage restés dans la bordure ; s'il n'y en a plus (bordure non
    simple, pont, impasse), on saute au sommet de bordure restant le plus
    proche (distance euclidienne).
    L'ordre obtenu permet de parcourir les sommets successivement.
    """
    border = np.asarray(border, dtype=int)
    remaining = set(border.tolist())

    cur = int(rng.choice(border))
    contour = [cur]
    remaining.discard(cur)

    def dist(a, b):
        return np.linalg.norm(vertices[a] - vertices[b])

    while remaining:
        nxt = [w for w in G[cur] if w in remaining] if cur in G else []
        pool = nxt if nxt else remaining
        cur = min(pool, key=lambda w: dist(cur, w))
        contour.append(cur)
        remaining.discard(cur)

    return contour


def build_geodesic_solver(vertices, faces, region):
    """
    Construit un solveur géodésique Potpourri3D
    sur toute la surface du bassin.
    """

    # Sélection des triangles dont les trois sommets
    # appartiennent au bassin.
    face_mask = region[faces].all(axis=1)
    faces_region = faces[face_mask]

    # Récupération des sommets utilisés dans ces triangles.
    used_vertices = np.unique(faces_region)

    # Correspondance entre indices globaux et indices locaux.
    global_to_local = np.full(len(vertices), -1, dtype=int)
    global_to_local[used_vertices] = np.arange(len(used_vertices))

    # Extraction des coordonnées des sommets du bassin.
    vertices_region = vertices[used_vertices].astype(np.float64)

    # Conversion des faces en indices locaux.
    faces_local = global_to_local[faces_region].astype(np.int32)

    # Création du solveur géodésique.
    solver = pp3d.MeshHeatMethodDistanceSolver(
        vertices_region,
        faces_local
    )

    return solver, global_to_local


def geodesic(solver, global_to_local, u, v, cache):
    """
    Distance géodésique entre deux sommets du bassin
    avec Potpourri3D.
    """

    # Conversion des indices globaux en indices locaux.
    u_local = global_to_local[u]
    v_local = global_to_local[v]

    # Vérification de l'appartenance au sous-maillage.
    if u_local == -1 or v_local == -1:
        return np.inf

    # Calcul des distances depuis u si nécessaire.
    if u_local not in cache:
        cache[u_local] = solver.compute_distance(int(u_local))

    # Distance géodésique entre u et v.
    return float(cache[u_local][v_local])


def length(solver, global_to_local, vertices, u, v, cache):
    """
    Calcule la distance géodésique entre deux sommets.
    """

    d = geodesic(solver, global_to_local, u, v, cache)

    # Distance euclidienne de secours si aucun chemin géodésique
    # valide n'est disponible.
    if not np.isfinite(d):
        return float(np.linalg.norm(vertices[u] - vertices[v]))

    return d


def vertex_cost(solver, global_to_local, vertices,
                contour, seg_len, i, cache):

    # Longueur du segment précédent.
    a = seg_len[i - 1]

    # Longueur du segment suivant.
    b = seg_len[i]

    # Distance géodésique entre les deux voisins du sommet i.
    c = geodesic(
        solver,
        global_to_local,
        contour[i - 1],
        contour[(i + 1) % len(contour)],
        cache
    )

    # Limitation de la distance.
    c = min(c, a + b)

    # Calcul du coût de suppression.
    return (a + b) / np.sqrt(c), c


def cut_corner(G, tip, new_path, contour):
    """Retire de l'objet la pointe : composante de `tip` une fois new_path coupé.
    Ne retire jamais un autre sommet du contour courant."""
    on_new = set(new_path)
    if tip in on_new:
        return
    H = G.subgraph(set(G.nodes) - on_new)
    corner = nx.node_connected_component(H, tip)
    if corner & (set(contour) - {tip}):  # new_path ne sépare pas la pointe
        corner = {tip}  # on retire seulement le sommet
    G.remove_nodes_from(corner)


def dce(white_mesh, boundary, region, n_keep=20, seed=0):

    vertices = np.asarray(white_mesh.vertices, dtype=np.float64)
    faces = np.asarray(white_mesh.faces, dtype=np.int32)

    G = build_graph(vertices, faces, region)
    solver, global_to_local = build_geodesic_solver(
        vertices, faces, region
    )
    cache = {}

    rng = np.random.default_rng(seed)
    contour = order_border(vertices, G, boundary, rng)

    n = len(contour)
    n_keep = max(n_keep, 3)

    if n <= n_keep:
        return np.asarray(contour, dtype=int)

    seg_len = [
        length(
            solver, global_to_local, vertices,
            contour[i], contour[(i + 1) % n], cache
        )
        for i in range(n)
    ]

    costs, gaps = [], []

    for i in range(n):
        k, c = vertex_cost(
            solver, global_to_local, vertices,
            contour, seg_len, i, cache
        )
        costs.append(k)
        gaps.append(c)

    while len(contour) > n_keep:

        i = int(np.argmin(costs))

        before = (i - 1) % len(contour)

        seg_len[before] = gaps[i]

        for lst in (contour, seg_len, costs, gaps):
            lst.pop(i)

        before = before if before < i else before - 1
        after = i % len(contour)

        for j in (before, after):
            costs[j], gaps[j] = vertex_cost(
                solver, global_to_local, vertices,
                contour, seg_len, j, cache
            )

    return np.asarray(contour, dtype=int)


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

    sub = snakemake.wildcards.sub
    test = snakemake.wildcards.test
    side = snakemake.wildcards.side

    n_vertices = len(white_mesh.vertices)

    # DCE : simplification de chaque bassin
    results = []

    for label in np.unique(basins):

        if label == 0:
            continue

        # Région initiale du bassin
        indices = np.flatnonzero(basins == label)

        if len(indices) < 3:
            continue

        # Adaptation de la région au DPF
        threshold = np.quantile(dpf_star[indices], 0.25)

        # Masque binaire filtré
        region = np.zeros(n_vertices, dtype=bool)
        region[indices[dpf_star[indices] >= threshold]] = True

        # Nettoyage : plus grande composante + trous remplis
        region = clean_region(white_mesh, region)
        if region is None:
            continue

        indices = np.flatnonzero(region)   # indices recalculés après nettoyage
        if len(indices) < 3:
            continue

        # Extraction de la bordure (sur la région nettoyée)
        boundary = utils.get_basin_borders(white_mesh, indices)
        n_boundary = len(boundary)

        if n_boundary < 3:
            continue

        print(
            f"Bassin {label}: "
            f"{n_boundary} sommets de bordure "
            f"(DPF threshold = {threshold:.4f})"
        )

        # Simplification pour chaque niveau
        for level in range(3, n_boundary - 1):

            print(
                f"Level: {level}: "
                f"In progess ... "
            )

            endpoints = dce(
                white_mesh,
                boundary,
                region,
                n_keep=level,
            )

            results.append({
                "method": "DCE",
                "subject": sub,
                "side": side,
                "test": test,
                "basin": int(label),
                "dpf_threshold": float(threshold),
                "n_region": len(indices),
                "n_boundary": n_boundary,
                "n_endpoints": len(endpoints),
                "idx_endpoints": ",".join(
                    map(str, endpoints.tolist())
                ),
            })

            print(
                f"Level: {level}: "
                f"End, n_endpoints: {len(endpoints)} "
            )

    df_results = pd.DataFrame(results)
    df_results.to_csv(
        snakemake.output.results_tsv,
        sep="\t",
        index=False,
    )