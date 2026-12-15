import os
import trimesh
import networkx as nx
import numpy as np
import pandas as pd
import utils
import potpourri3d as pp3d
import plotly.graph_objects as go
import slam.io as sio
import slam.texture as stex
import slam.topology as stop
import slam.plot as splt


def build_graph(mesh):
    """
    Construit le graphe topologique pondéré d'un maillage.

    Les nœuds correspondent aux sommets locaux et les poids
    des arêtes à leurs longueurs euclidiennes.
    """

    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int32)

    edges = np.vstack([
        faces[:, [0, 1]],
        faces[:, [1, 2]],
        faces[:, [2, 0]]
    ])

    edges = np.unique(np.sort(edges, axis=1), axis=0)

    edge_lengths = np.linalg.norm(
        vertices[edges[:, 0]] - vertices[edges[:, 1]],
        axis=1
    )

    graph = nx.Graph()
    graph.add_nodes_from(range(len(vertices)))
    graph.add_weighted_edges_from(
        zip(edges[:, 0], edges[:, 1], edge_lengths)
    )

    return graph


def build_submesh(mesh, indices, process=False):
    """
    Extrait un sous-maillage à partir d'une sélection de sommets.

    Les sommets et les faces du sous-maillage utilisent une numérotation
    locale. Deux tableaux permettent de convertir les indices entre
    le maillage original et le sous-maillage.

    Parameters
    ----------
    mesh : trimesh.Trimesh
        Maillage original.

    indices : array-like
        Indices globaux des sommets à conserver.

    process : bool, default=False
        Active ou non le traitement automatique de Trimesh.

    Returns
    -------
    submesh : trimesh.Trimesh
        Sous-maillage extrait.

    global_to_local : np.ndarray
        Correspondance des indices globaux vers les indices locaux.
        Les sommets non sélectionnés sont associés à -1.
    """

    # Correspondance inverse : indices globaux vers indices locaux
    global_to_local = np.full(len(mesh.vertices), -1, dtype=int)
    global_to_local[indices] = np.arange(len(indices))

    # Conservation des faces dont tous les sommets appartiennent
    # à la sélection
    face_mask = (global_to_local[mesh.faces] >= 0).all(axis=1)

    # Conversion des indices globaux en indices locaux
    submesh_faces = global_to_local[mesh.faces[face_mask]]

    # Construction du sous-maillage
    submesh = trimesh.Trimesh(
        vertices=mesh.vertices[indices],
        faces=submesh_faces,
        process=process
    )

    return submesh, global_to_local


def order_border(vertices, graph, boundary, rng):
    """
    Ordonne les sommets de bordure pour former un contour unique.

    Le parcours suit en priorité les voisins du graphe appartenant
    à la bordure. Lorsqu'aucun voisin n'est disponible, le sommet
    restant le plus proche spatialement est sélectionné.

    Parameters
    ----------
    vertices : np.ndarray
        Coordonnées des sommets du sous-maillage.

    graph : nx.Graph
        Graphe topologique du sous-maillage.

    boundary : np.ndarray
        Indices locaux des sommets de bordure.

    rng : np.random.Generator
        Générateur aléatoire utilisé pour choisir le sommet initial.

    Returns
    -------
    contour : list
        Indices locaux des sommets ordonnés.
    """

    boundary = np.asarray(boundary, dtype=int)
    remaining = set(boundary.tolist())

    # Initialisation aléatoire du contour
    current = int(rng.choice(boundary))
    contour = [current]
    remaining.discard(current)

    while remaining:

        # Sommets voisins encore présents dans la bordure
        neighbors = [
            vertex for vertex in graph[current]
            if vertex in remaining
        ] if current in graph else []

        # Priorité aux voisins topologiques,
        # sinon sélection du sommet spatialement le plus proche
        candidates = neighbors if neighbors else remaining

        current = min(
            candidates,
            key=lambda vertex: np.linalg.norm(
                vertices[current] - vertices[vertex]
            )
        )

        contour.append(current)
        remaining.discard(current)

    return contour


def geodesic(solver, u, v, cache):
    """
    Calcule la distance géodésique entre deux sommets locaux
    à l'aide de Potpourri3D.

    Les distances calculées depuis un sommet source sont mises
    en cache pour éviter les calculs répétitifs.
    """

    if u not in cache:
        cache[u] = solver.compute_distance(int(u))

    return float(cache[u][v])


def length(solver, vertices, u, v, cache):
    """
    Calcule la distance géodésique entre deux sommets locaux.

    Si la distance géodésique n'est pas finie, utilise la
    distance euclidienne comme solution de secours.
    """

    distance = geodesic(solver, u, v, cache)

    if not np.isfinite(distance):
        distance = np.linalg.norm(vertices[u] - vertices[v])

    return float(distance)


def vertex_cost(solver, contour, segment_lengths, i, cache):
    """
    Calcule le coût de suppression d'un sommet du contour.

    Le coût dépend des longueurs géodésiques des deux segments
    adjacents et de la distance géodésique entre ses deux voisins.

    Returns
    -------
    cost : float
        Coût de suppression du sommet.

    gap : float
        Distance entre les deux voisins après suppression.
    """

    # Longueurs des segments adjacents
    previous_length = segment_lengths[i - 1]
    next_length = segment_lengths[i]

    # Distance géodésique entre les deux voisins
    previous_vertex = contour[i - 1]
    next_vertex = contour[(i + 1) % len(contour)]

    gap = geodesic(
        solver,
        previous_vertex,
        next_vertex,
        cache
    )

    # La nouvelle distance ne peut pas dépasser
    # la somme des deux segments existants
    gap = min(gap, previous_length + next_length)

    # Coût de suppression
    cost = (previous_length + next_length) / np.sqrt(gap)

    return cost, gap


def dce(basin, contour, solver, n_keep=20):
    """
    Simplifie un contour par Dynamic Contour Evolution (DCE).

    Toutes les opérations utilisent les indices locaux du sous-maillage.

    Parameters
    ----------
    basin : trimesh.Trimesh
        Sous-maillage du bassin.

    contour : array-like
        Contour initial ordonné, en indices locaux.

    solver : pp3d.MeshHeatMethodDistanceSolver
        Solveur de distances géodésiques.

    n_keep : int
        Nombre de sommets à conserver.

    Returns
    -------
    endpoints : np.ndarray
        Indices locaux des sommets conservés.
    """

    # Copie pour préserver le contour initial entre les niveaux
    contour = list(contour)

    vertices = np.asarray(basin.vertices, dtype=np.float64)

    n = len(contour)
    n_keep = max(n_keep, 3)

    if n <= n_keep:
        return np.asarray(contour, dtype=int)

    cache = {}

    # Longueurs géodésiques des segments du contour
    segment_lengths = [
        length(
            solver, vertices,
            contour[i], contour[(i + 1) % n],
            cache
        )
        for i in range(n)
    ]

    # Coûts initiaux de suppression
    costs, gaps = [], []

    for i in range(n):
        cost, gap = vertex_cost(
            solver, contour, segment_lengths, i, cache
        )
        costs.append(cost)
        gaps.append(gap)

    # Suppression progressive des sommets
    while len(contour) > n_keep:

        i = int(np.argmin(costs))

        # Mise à jour du segment reliant les deux voisins
        before = (i - 1) % len(contour)
        segment_lengths[before] = gaps[i]

        # Suppression du sommet et de ses informations
        for values in (contour, segment_lengths, costs, gaps):
            values.pop(i)

        # Indices des deux sommets voisins dans le contour actualisé
        before = before if before < i else before - 1
        after = i % len(contour)

        # Recalcul des coûts locaux
        for j in (before, after):
            costs[j], gaps[j] = vertex_cost(
                solver, contour, segment_lengths, j, cache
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


def reconstruct_loop(graph, endpoints):
    """
    Relie les endpoints consécutifs (ordre du contour d'origine) par des plus
    courts chemins dans le bassin, sans réutiliser les sommets déjà tracés.

    Retourne la boucle fermée (indices locaux) et le nombre de segments
    pour lesquels aucun chemin libre n'existe.
    """
    endpoints = [int(e) for e in endpoints]
    k = len(endpoints)

    loop, n_conflicts = [], 0
    blocked = set(endpoints)              # un chemin ne traverse jamais un autre endpoint

    for i in range(k):
        u, v = endpoints[i], endpoints[(i + 1) % k]

        # free = graph.subgraph((set(graph) - blocked) | {u, v})
        # try:
        #     path = nx.shortest_path(free, u, v, weight="weight")
        # except nx.NetworkXNoPath:
        path = nx.shortest_path(graph, u, v, weight="weight")   # repli : croisement toléré
        #n_conflicts += 1

        loop.extend(path[:-1])
        #blocked.update(path)

    return np.asarray(loop, dtype=int), n_conflicts


def fill_contour(mesh, loop, border):
    """
    Retourne le masque des sommets conservés à l'intérieur d'une boucle fermée.

    loop   : sommets de la boucle (indices locaux), construite en reliant les
             endpoints consécutifs par des chemins dans le bassin (cordes).
    border : indices locaux des sommets de la bordure d'origine.

    Principe : on retire la boucle du graphe du maillage. Toute composante
    qui touche la bordure d'origine est du côté « perdu » ; le reste, plus
    la boucle elle-même, est conservé.
    """
    loop = set(int(v) for v in loop)
    border = set(int(v) for v in border)

    # Graphe des sommets sans ceux de la boucle
    graph = nx.Graph()
    graph.add_nodes_from(set(range(len(mesh.vertices))) - loop)
    graph.add_edges_from(
        (a, b) for a, b in mesh.edges_unique
        if a not in loop and b not in loop
    )

    # Composantes qui touchent la bordure = région perdue
    lost = set()
    for comp in nx.connected_components(graph):
        if comp & border:
            lost |= comp

    region = np.ones(len(mesh.vertices), dtype=bool)
    region[list(lost)] = False
    return region


def dice_score(mask_a, mask_b):
    """Dice entre deux masques booléens de même taille."""
    mask_a = np.asarray(mask_a, dtype=bool)
    mask_b = np.asarray(mask_b, dtype=bool)

    intersection = np.count_nonzero(mask_a & mask_b)
    denominator = np.count_nonzero(mask_a) + np.count_nonzero(mask_b)

    if denominator == 0:
        return np.nan

    return 2.0 * intersection / denominator


if __name__ == "__main__":

    white_mesh = sio.load_mesh(snakemake.input.white_gii)
    dpf_star = sio.load_texture(snakemake.input.dpf_white_gii).darray[0]
    basins = sio.load_texture(snakemake.input.basins_white_gii).darray[0]

    sub = snakemake.wildcards.sub
    test = snakemake.wildcards.test
    side = snakemake.wildcards.side

    vertices = white_mesh.vertices
    faces = white_mesh.faces

    n_vertices = len(vertices)

    # DCE : simplification de chaque bassin
    results = []

    for label in np.unique(basins):
        
        if label in [0, -1]:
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

        # Sous-maillage et graphe
        basin, global_to_local = build_submesh(white_mesh, indices)
        graph_basin = build_graph(basin)
        basin_area = basin.area

        boundaries = stop.mesh_boundary(basin)
        boundary = max(boundaries, key=len)
        n_boundary = len(boundary)
        if n_boundary < 3:
            continue

        # # Contour initial ordonné
        # rng = np.random.default_rng(seed=0)
        # contour = order_border(basin.vertices, graph_basin, boundary_loc, rng)

        solver = pp3d.MeshHeatMethodDistanceSolver(
            np.asarray(basin.vertices, dtype=np.float64),
            np.asarray(basin.faces, dtype=np.int32),
        )

        print(f"Bassin {label}: {n_boundary} sommets de bordure "
              f"(DPF threshold = {threshold:.4f})")

        for level in range(3, n_boundary - 1):

            print(f"Level: {level}: In progress ...")

            endpoints_loc = dce(basin, boundary, solver, n_keep=level)
            loop, n_conflicts = reconstruct_loop(graph_basin, endpoints_loc)
            new_region = fill_contour(basin, loop, boundary)

            # Aire conservée : faces dont les 3 sommets sont conservés
            kept_faces = new_region[basin.faces].all(axis=1)
            simplified_area = basin.area_faces[kept_faces].sum()
            area_lost = basin_area - simplified_area

            #Dice
            dice = dice_score(region[indices], new_region) #dice sur les sommets

            endpoints = indices[endpoints_loc]   # retour en indices globaux

            results.append({
                "method": "DCE",
                "subject": sub,
                "side": side,
                "test": test,
                "basin": int(label),
                "dpf_threshold": float(threshold),
                "basin_area": basin_area,
                "simplified_area": simplified_area,
                "area_lost": area_lost,
                "dice": dice,
                "area_lost_percent": 100 * area_lost / basin_area,
                "n_region": len(indices),
                "n_boundary": n_boundary,
                "n_endpoints": len(endpoints),
                "n_conflicts": n_conflicts,
                "idx_endpoints": ",".join(map(str, endpoints.tolist())),
            })

            
            # ------------------------------------------------------------------
            # Plot par bassin et par niveau
            # ------------------------------------------------------------------

            # Texture : 1 = zone conservée (vert), 0 = zone perdue (rouge)
            # new_region est le masque de sommets renvoyé par fill_contour
            basin_tex = new_region.astype(float)

            plot = splt.plot_mesh(
                {
                    "vertices": basin.vertices,
                    "faces": basin.faces,
                },
                {
                    "values": basin_tex,
                    "mode": "vertex",
                },
                {
                    "template": None,
                    # colorscale discrète : rouge clair (perdu) / vert clair (conservé)
                    "colorscale": [
                        [0.0, "lightcoral"],
                        [0.499, "lightcoral"],
                        [0.5, "lightgreen"],
                        [1.0, "lightgreen"],
                    ],
                    "cmin": 0,
                    "cmax": 1,
                },
                caption=False,
            )

            # Arêtes du maillage (NaN = séparateur entre deux segments)
            edge_vertices = basin.vertices[basin.edges_unique]   # (n_edges, 2, 3)

            coords = np.full((len(edge_vertices), 3, 3), np.nan)
            coords[:, :2, :] = edge_vertices

            plot.add_trace(
                go.Scatter3d(
                    x=coords[:, :, 0].ravel(),
                    y=coords[:, :, 1].ravel(),
                    z=coords[:, :, 2].ravel(),
                    mode="lines",
                    line={"color": "gray", "width": 1},
                    hoverinfo="skip",
                    showlegend=False,
                )
            )

            # Décalage le long de la normale pour que les marqueurs
            # ne soient pas cachés par la surface
            offset = 0.3 * basin.vertex_normals

            # Sommets de la boucle (hors endpoints) : marqueurs noirs
            loop_only = np.setdiff1d(loop, endpoints_loc)
            pts_loop = basin.vertices[loop_only] + offset[loop_only]

            plot.add_trace(
                go.Scatter3d(
                    x=pts_loop[:, 0],
                    y=pts_loop[:, 1],
                    z=pts_loop[:, 2],
                    mode="markers",
                    marker={"size": 2.5, "color": "black"},
                    name="Boucle",
                    showlegend=True,
                )
            )

            # Endpoints DCE : marqueurs rouges (contour noir pour les distinguer
            # de la zone perdue)
            pts_end = basin.vertices[endpoints_loc] + offset[endpoints_loc]

            plot.add_trace(
                go.Scatter3d(
                    x=pts_end[:, 0],
                    y=pts_end[:, 1],
                    z=pts_end[:, 2],
                    mode="markers",
                    marker={
                        "size": 5,
                        "color": "red",
                        "line": {"color": "black", "width": 1},
                    },
                    name="Endpoints",
                    showlegend=True,
                )
            )

            plot.update_layout(
                title=(
                    f"{sub} {side} {test} - bassin {int(label)} - "
                    f"niveau {level} | Dice = {dice:.3f} | "
                    f"aire perdue = {100 * area_lost / basin_area:.1f} % "
                ),
                legend={"x": 0.01, "y": 0.99},
            )

            # Sauvegarde (évite d'ouvrir des dizaines de fenêtres)
            output_dir = (
                f"/envau/work/meca/users/2025_laffite.z/code/these/"
                f"benchmark/res/test_dce/derivatives/subjects/"
                f"{sub}/03_plots/dce/basins/{label}"
            )

            os.makedirs(output_dir, exist_ok=True)

            plot.write_html(
                f"{output_dir}/{sub}_{label}_level_{level}.html"
            )

            print(f"Level: {level}: End, n_endpoints: {len(endpoints)}")

    df_results = pd.DataFrame(results)
    df_results.to_csv(
        snakemake.output.results_tsv,
        sep="\t",
        index=False,
    )