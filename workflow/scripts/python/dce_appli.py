import os
import math
import numpy as np
import pandas as pd
import trimesh
import plotly.graph_objects as go
from scipy.spatial.distance import pdist
from scipy.signal import find_peaks
import potpourri3d as pp3d
import networkx as nx
import slam.io as sio
import slam.topology as stop
import slam.plot as splt
import slam.curvature as scurv


def build_submesh(mesh, indices, pro=False):
    """
    Retourne un sous-mesh propre à partir d'une sélection de vertices.
    """

    vertex_mapping = {old: new for new, old in enumerate(indices)}

    vertices = mesh.vertices[indices]

    faces = [
        [vertex_mapping[v] for v in face]
        for face in mesh.faces
        if all(v in vertex_mapping for v in face)
    ]

    return trimesh.Trimesh(vertices=vertices, faces=np.array(faces), process=pro)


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


def geodesic_matrix(solver, vertices, contour, cache):
    """
    Matrice (n, n) des distances géodésiques entre sommets du contour.
    Le cache de compute_dce est réutilisé : chaque ligne = un compute_distance.
    """
    n = len(contour)
    D = np.full((n, n), np.inf)

    for a_pos, u in enumerate(contour):
        for b_pos, v in enumerate(contour):
            if b_pos <= a_pos:
                continue
            d = length(solver, vertices, u, v, cache)
            D[a_pos, b_pos] = D[b_pos, a_pos] = d

    return D



def k_mean_contour(solver, vertices, contour, cache=None, s_max=None):

    if cache is None:
        cache = {}

    n = len(contour)

    if n < 3:
        vide = np.full((0, 0, n), -1)
        return np.full((0, 0, n), np.nan), vide, vide.copy(), None

    s_max = n - 2 if s_max is None else min(s_max, n - 2)

    # Matrice des distances géodésiques
    D = geodesic_matrix(solver, vertices, contour, cache)

    shape = (s_max, s_max, n)

    K = np.full(shape, np.nan)
    P = np.full(shape, -1, dtype=int)
    N = np.full(shape, -1, dtype=int)

    # Informations détaillées du calcul DCE
    details = {
        "a": np.full(shape, np.nan),
        "b": np.full(shape, np.nan),
        "c": np.full(shape, np.nan),
        "c_geodesic": np.full(shape, np.nan),
        "c_sum": np.full(shape, np.nan),
        "c_formula": np.full(shape, "", dtype=object),
    }

    for i in range(n):

        for sp in range(1, s_max + 1):

            prev = (i - sp) % n
            a = D[prev, i]

            for sn in range(1, min(s_max, n - 1 - sp) + 1):

                j = (i + sn) % n

                b = D[i, j]
                c_geodesic = D[prev, j]
                c_sum = a + b

                c = min(c_geodesic, c_sum)

                # Sommets testés
                P[sp - 1, sn - 1, i] = contour[prev]
                N[sp - 1, sn - 1, i] = contour[j]

                # Stockage des variables
                details["a"][sp - 1, sn - 1, i] = a
                details["b"][sp - 1, sn - 1, i] = b
                details["c"][sp - 1, sn - 1, i] = c
                details["c_geodesic"][sp - 1, sn - 1, i] = c_geodesic
                details["c_sum"][sp - 1, sn - 1, i] = c_sum

                if c_geodesic <= c_sum:
                    details["c_formula"][sp - 1, sn - 1, i] = (
                        "c = d_geo(prev, next)"
                    )
                else:
                    details["c_formula"][sp - 1, sn - 1, i] = (
                        "c = a + b"
                    )

                if not np.isfinite(a + b) or not np.isfinite(c) or c <= 0:
                    continue

                K[sp - 1, sn - 1, i] = (a + b) / np.sqrt(c)

    return K, P, N, details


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
    cost = (previous_length + next_length) / np.sqrt(gap) if gap > 0 else np.inf

    return cost, gap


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
        
        if label not in [7, 16, 251, 296]:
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

        # Sous-maillage
        basin = build_submesh(white_mesh, indices)

        # Contour : plus grand bord du bassin (indices locaux)
        boundaries = stop.mesh_boundary(basin)
        if not boundaries:
            continue

        contour = np.asarray(max(boundaries, key=len), dtype=int)
        if len(contour) < 3:
            continue

        solver = pp3d.MeshHeatMethodDistanceSolver(
            np.asarray(basin.vertices, dtype=np.float64),
            np.asarray(basin.faces, dtype=np.int32),
        )

        # Graphe du bassin pour tracer les chemins
        graph_basin = build_graph(basin)

        # Matrice complète : toutes les combinaisons (sp, sn)
        cache = {}

        K, P, N, details = k_mean_contour(
            solver,
            basin.vertices,
            contour,
            cache=cache,
        )

        # Affichage : voisinages symétriques seulement
        s = np.arange((len(contour) - 1) // 2)

        k_frames = K[s, s]
        p_frames = P[s, s]
        n_frames = N[s, s]

        tailles = np.arange(1, len(s) + 1)

        cmins = np.nanmin(k_frames, axis=1)
        cmaxs = np.nanmax(k_frames, axis=1)

        plot = splt.plot_mesh(
            {
                "vertices": basin.vertices,
                "faces": basin.faces,
            },
            None,
            None,
            caption=False,
        )

        # ---------------------------------------------------------
        # Affichage des arêtes du maillage
        # ---------------------------------------------------------
        edge_vertices = basin.vertices[basin.edges_unique]

        coords = np.full((len(edge_vertices), 3, 3), np.nan)
        coords[:, :2, :] = edge_vertices

        plot.add_trace(
            go.Scatter3d(
                x=coords[:, :, 0].ravel(),
                y=coords[:, :, 1].ravel(),
                z=coords[:, :, 2].ravel(),
                mode="lines",
                line={"color": "black", "width": 1},
                showlegend=False,
                hoverinfo="skip",
            )
        )

        # ---------------------------------------------------------
        # Construction des boucles prédécesseur -> sommet -> suivant
        # pour chaque taille et chaque sommet
        # ---------------------------------------------------------
        normals = np.asarray(basin.vertex_normals)
        vertices = np.asarray(basin.vertices)

        edge_mean = basin.edges_unique_length.mean()

        offset_line = 0.15 * edge_mean
        offset_marker = 0.40 * edge_mean

        loops = []

        for t in tailles:

            traces = []

            for i in range(len(contour)):

                # Sommets extrêmes du chemin
                endpoints = [
                    p_frames[t - 1, i],
                    contour[i],
                    n_frames[t - 1, i],
                ]

                # Reconstruction du chemin sur le maillage
                loop, _ = reconstruct_loop(graph_basin, endpoints)

                loop = np.asarray(loop, dtype=int)

                # -------------------------------------------------
                # Récupération des valeurs calculées dans K
                # -------------------------------------------------
                a = details["a"][t - 1, t - 1, i]
                b = details["b"][t - 1, t - 1, i]
                c = details["c"][t - 1, t - 1, i]

                c_geo = details["c_geodesic"][t - 1, t - 1, i]
                c_sum = details["c_sum"][t - 1, t - 1, i]

                c_formula = details["c_formula"][t - 1, t - 1, i]

                cost = K[t - 1, t - 1, i]

                # -------------------------------------------------
                # Calcul des coordonnées de la boucle
                # -------------------------------------------------
                is_end = np.isin(loop, endpoints)

                offset = np.where(
                    is_end,
                    offset_marker,
                    offset_line,
                )

                pts = (
                    vertices[loop]
                    + offset[:, None] * normals[loop]
                )

                # -------------------------------------------------
                # Informations affichées au survol
                # -------------------------------------------------
                customdata_loop = np.tile(
                    np.array(
                        [
                            indices[contour[i]],
                            indices[p_frames[t - 1, i]],
                            indices[n_frames[t - 1, i]],
                            a,
                            b,
                            c,
                            c_geo,
                            c_sum,
                            str(c_formula),
                            cost,
                        ],
                        dtype=object,
                    ),
                    (len(pts), 1),
                )

                # -------------------------------------------------
                # Création de la trace Plotly
                # -------------------------------------------------
                traces.append(
                    go.Scatter3d(
                        x=pts[:, 0],
                        y=pts[:, 1],
                        z=pts[:, 2],
                        mode="lines+markers",
                        marker={
                            "size": np.where(is_end, 9, 1),
                            "color": np.where(
                                is_end,
                                "black",
                                "red",
                            ).tolist(),
                        },
                        line={
                            "width": 6,
                            "color": "red",
                        },
                        name=f"sommet {indices[contour[i]]}",
                        visible="legendonly",
                        showlegend=True,
                        customdata=customdata_loop,
                        hovertemplate=(
                            "<b>DCE - Sommet sélectionné</b><br>"
                            "<br>"
                            "Sommet : %{customdata[0]}<br>"
                            "Prédécesseur : %{customdata[1]}<br>"
                            "Suivant : %{customdata[2]}<br>"
                            "<br>"
                            "<b>Distances</b><br>"
                            "a = %{customdata[3]:.6f}<br>"
                            "b = %{customdata[4]:.6f}<br>"
                            "c = %{customdata[5]:.6f}<br>"
                            "<br>"
                            "<b>Calcul de c</b><br>"
                            "Distance directe : %{customdata[6]:.6f}<br>"
                            "a + b : %{customdata[7]:.6f}<br>"
                            "Formule utilisée : %{customdata[8]}<br>"
                            "<br>"
                            "<b>Coût DCE</b><br>"
                            "DCE = (a + b) / sqrt(c)<br>"
                            "DCE = %{customdata[9]:.6f}"
                            "<extra></extra>"
                        ),
                    )
                )

            loops.append(traces)

        # ---------------------------------------------------------
        # Points du contour colorés par le DCE
        # ---------------------------------------------------------
        points = vertices[contour]

        voisins = np.stack(
            (
                indices[p_frames],
                indices[n_frames],
            ),
            axis=-1,
        )

        contour_trace = len(plot.data)

        plot.add_trace(
            go.Scatter3d(
                x=points[:, 0],
                y=points[:, 1],
                z=points[:, 2],
                mode="markers",
                marker={
                    "size": 6,
                    "color": k_frames[0],
                    "colorscale": "Turbo",
                    "cmin": cmins[0],
                    "cmax": cmaxs[0],
                    "colorbar": {"title": "DCE"},
                },
                text=indices[contour],
                customdata=voisins[0],
                hovertemplate=(
                    "Sommet %{text}<br>"
                    "Prédécesseur : %{customdata[0]}<br>"
                    "Suivant : %{customdata[1]}<br>"
                    "DCE : %{marker.color:.6f}"
                    "<extra></extra>"
                ),
                showlegend=False,
            )
        )

        # ---------------------------------------------------------
        # Ajout des traces correspondant à la première taille
        # ---------------------------------------------------------
        first_loop = len(plot.data)

        for trace in loops[0]:
            plot.add_trace(trace)

        loop_traces = list(
            range(first_loop, len(plot.data))
        )

        # ---------------------------------------------------------
        # Une frame par taille de voisinage
        # ---------------------------------------------------------
        plot.frames = [
            go.Frame(
                name=str(t),
                data=[
                    go.Scatter3d(
                        marker={
                            "color": k_frames[t - 1],
                            "cmin": cmins[t - 1],
                            "cmax": cmaxs[t - 1],
                        },
                        customdata=voisins[t - 1],
                    )
                ] + loops[t - 1],
                traces=[contour_trace] + loop_traces,
            )
            for t in tailles
        ]

        # ---------------------------------------------------------
        # Slider pour changer la taille du voisinage
        # ---------------------------------------------------------
        steps = [
            {
                "method": "animate",
                "label": str(t),
                "args": [
                    [str(t)],
                    {
                        "mode": "immediate",
                        "frame": {
                            "duration": 0,
                            "redraw": True,
                        },
                    },
                ],
            }
            for t in tailles
        ]

        plot.update_layout(
            showlegend=True,
            legend={
                "x": 0,
                "y": 1,
            },
            sliders=[
                {
                    "steps": steps,
                    "currentvalue": {
                        "prefix": "Taille de voisinage : ",
                    },
                }
            ],
        )

        # ---------------------------------------------------------
        # Enregistrement du fichier HTML
        # ---------------------------------------------------------
        output_dir = (
            f"/envau/work/meca/users/2025_laffite.z/code/these/"
            f"benchmark/res/test_dce/derivatives/subjects/"
            f"{sub}/03_plots/dce/distrib/"
        )

        os.makedirs(output_dir, exist_ok=True)

        plot.write_html(
            f"{output_dir}/dce_{sub}_{test}_{side}_bassin{int(label)}.html"
        )

