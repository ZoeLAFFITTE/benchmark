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


def contour_turning(mesh):
    """
    Retourne :
    - boundary_vertices : indices des sommets du contour
    - interior_angles : somme des angles intérieurs (radians)
    - turning_angles : angles de virage (radians)
    """
    F = mesh.faces

    # Identification des arêtes frontières
    counts = np.zeros(len(mesh.edges_unique), dtype=int)
    np.add.at(counts, mesh.faces_unique_edges.ravel(), 1)

    boundary_edges = mesh.edges_unique[counts == 1]
    boundary_vertices = np.unique(boundary_edges)

    # Somme des angles des triangles à chaque sommet
    theta = np.zeros(len(mesh.vertices))
    np.add.at(theta, F.ravel(), mesh.face_angles.ravel())

    # # Angles intérieurs et angles de virage
    # interior_angles = theta[boundary_vertices]
    # turning_angles = np.pi - interior_angles

    # Angles intérieurs et angles de virage en degrés
    interior_angles = np.degrees(theta[boundary_vertices])
    turning_angles = 180 - interior_angles

    return boundary_vertices, interior_angles, turning_angles


def compute_discrete_geodesic_curvature(mesh, region_mask, degrees=True):
    """
    Calcule la courbure géodésique discrète (kappa_g) et les angles (theta, beta)
    pour le contour d'une région définie sur un maillage 3D complet.
    
    Basé sur la formulation de Polthier & Schmies (konrad.pdf).
    
    Paramètres
    ----------
    mesh : trimesh.Trimesh
        Le maillage triangulé 3D complet (ex: white_mesh).
    region_mask : np.ndarray (bool)
        Masque booléen de taille (n_vertices,) indiquant les sommets de la région.
    degrees : bool, optionnel (par défaut True)
        Si True, renvoie les angles et la courbure en degrés. Sinon en radians.
        
    Retours
    -------
    results : dict
        - 'boundary_vertices' : ndarray (indices des sommets du contour)
        - 'kappa_g'           : ndarray (courbure géodésique discrète à chaque sommet du contour)
        - 'theta'             : ndarray (angle total au sommet sur l'ensemble du maillage 3D)
        - 'beta'              : ndarray (angle intérieur au sommet dans la région)
    """
    # 1. Angles de chaque coin de triangle sur le maillage complet (en radians)
    face_angles = mesh.face_angles  # Forme (n_faces, 3)
    
    # 2. Angle total theta(p) pour TOUS les sommets du maillage 3D complet
    theta_full = np.zeros(len(mesh.vertices), dtype=float)
    np.add.at(theta_full, mesh.faces.ravel(), face_angles.ravel())
    
    # 3. Identification des triangles de la région
    # Un triangle appartient à la région si ses 3 sommets font partie de la région
    faces_in_region_mask = region_mask[mesh.faces].all(axis=1)
    
    region_faces = mesh.faces[faces_in_region_mask]
    region_face_angles = face_angles[faces_in_region_mask]
    
    # 4. Angle intérieur beta(p) pour les triangles de la région
    beta_full = np.zeros(len(mesh.vertices), dtype=float)
    np.add.at(beta_full, region_faces.ravel(), region_face_angles.ravel())
    
    # 5. Identification des sommets du contour
    # Sommets qui appartiennent à la région ET qui touchent au moins une face extérieure
    outside_faces = mesh.faces[~faces_in_region_mask]
    boundary_vertices = np.intersect1d(
        np.unique(region_faces),
        np.unique(outside_faces)
    )
    
    # Extraction des angles aux sommets du contour
    theta_b = theta_full[boundary_vertices]
    beta_b = beta_full[boundary_vertices]
    # Calcul de base en radians (formule de Polthier & Schmies)
    kappa_g = np.pi - (2.0 * np.pi * beta_b / theta_b)
    
    # 6. Courbure géodésique discrète (Polthier & Schmies)
    # kappa_g = pi - (2 * pi * beta) / theta   [radians]
    # kappa_g = 180 - (360 * beta) / theta      [degrés]
    if degrees:
        theta_res = np.degrees(theta_b)
        beta_res = np.degrees(beta_b)
        kappa_g = np.degrees(kappa_g)  # Conversion directe ! kappa_g = 180.0 - (360.0 * beta_b / theta_b)
    else:
        theta_res = theta_b
        beta_res = beta_b
        kappa_g = np.pi - (2.0 * np.pi * beta_b / theta_b)
        
    return boundary_vertices, kappa_g, theta_res, beta_res


def clean(x):
    x = np.asarray(x, dtype=float).copy()
    x[~np.isfinite(x)] = np.nan
    return x


if __name__ == "__main__":
    np.set_printoptions(threshold=np.inf)

    white_mesh = sio.load_mesh(snakemake.input.white_gii)
    dpf_star = sio.load_texture(snakemake.input.dpf_white_gii).darray[0]
    basins = sio.load_texture(snakemake.input.basins_white_gii).darray[0]

    sub = str(snakemake.wildcards.sub).strip()
    test = str(snakemake.wildcards.test).strip()
    side = str(snakemake.wildcards.side).strip()

    vertices = white_mesh.vertices
    faces = white_mesh.faces
    n_vertices = len(vertices)

    results = []

    # Estimation des courbures principales
    PrincipalCurvatures, _, _ = (
        scurv.curvatures_and_derivatives(white_mesh)
    )

    # Courbures calculées sur le mesh complet
    gaussian_curv_all = (
        PrincipalCurvatures[0, :] * PrincipalCurvatures[1, :]
    )

    mean_curv_all = 0.5 * (
        PrincipalCurvatures[0, :] + PrincipalCurvatures[1, :]
    )

    shapeIndex_all, curvedness_all = (
        scurv.decompose_curvature(PrincipalCurvatures)
    )

    gaussian_curv_norm_all = np.full(n_vertices, np.nan)
    mean_curv_norm_all = np.full(n_vertices, np.nan)
    curvedness_norm_all = np.full(n_vertices, np.nan)
    shapeIndex_norm_all = np.full(n_vertices, np.nan)
    k_cost_all = np.full(len(vertices), np.nan)
    k_cost_norm_all = np.full(len(vertices), np.nan)
    all_borders = np.full(len(vertices), np.nan)

    # ---- Boucle sur les bassins ----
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

        basin = build_submesh(white_mesh, indices)
        trimesh.repair.fix_normals(basin)
        print(basin.is_watertight)

        # Restriction aux sommets du bassin
        principal_curv = PrincipalCurvatures[:, indices]

        #######################################################################
        # Gaussian curvature
        gaussian_curv = clean(
            principal_curv[0, :] * principal_curv[1, :]
        )

        #######################################################################
        # Mean curvature
        mean_curv = clean(
            0.5 * (principal_curv[0, :] + principal_curv[1, :])
        )

        #######################################################################
        # ShapeIndex and Curvedness
        shapeIndex, curvedness = (
            scurv.decompose_curvature(principal_curv)
        )

        shapeIndex = clean(shapeIndex)
        curvedness = clean(curvedness)

        #######################################################################
        # Normalisation par la taille
        # Courbure : 1/L -> * s
        # Courbure gaussienne : 1/L² -> * s²

        s = np.sqrt(basin.area)

        curvedness_norm = curvedness * s
        mean_curv_norm = mean_curv * s
        gaussian_curv_norm = gaussian_curv * s**2
        shapeIndex_norm = shapeIndex.copy()

        #######################################################################
        # Extraction du contour du bassin

        loop = max(stop.mesh_boundary(basin), key=len)

        # Indices des sommets du contour dans le mesh original
        idx = indices[loop]

        # courbure géodésique
        bv, kg, theta, beta = compute_discrete_geodesic_curvature(white_mesh, region)

        def on_loop(values):
            full = np.full(n_vertices, np.nan)
            full[bv] = values
            return full[idx]

        kappa_g, theta_res, beta_res = map(on_loop, (kg, theta, beta))

        #######################################################################
        # Courbures sur le contour du bassin
        # Valeurs non normalisées

        gaussian_curv_boundary = gaussian_curv[loop]
        mean_curv_boundary = mean_curv[loop]
        shapeIndex_boundary = shapeIndex[loop]
        curvedness_boundary = curvedness[loop]

        #######################################################################
        # Courbures normalisées sur le contour

        gaussian_curv_norm_boundary = gaussian_curv_norm[loop]
        mean_curv_norm_boundary = mean_curv_norm[loop]
        shapeIndex_norm_boundary = shapeIndex_norm[loop]
        curvedness_norm_boundary = curvedness_norm[loop]

        #######################################################################
        # Coût DCE
        solver = pp3d.MeshHeatMethodDistanceSolver(
            np.asarray(basin.vertices, dtype=np.float64),
            np.asarray(basin.faces, dtype=np.int32),
        )

        cache = {}
        contour = list(loop)
        n = len(contour)

        # Longueurs géodésiques des segments du contour
        segment_lengths = [
            length(
                solver, basin.vertices,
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
        
        costs_norm = np.asarray(costs) / np.sqrt(s)

        #######################################################################
        # Stockage des résultats

        results.append({
            "subject": sub,
            "test": test,
            "side": side,
            "basin": label,

            # Géométrie
            "basin_scale": s,

            # Indices des sommets
            "indices": indices,
            "boundary_indices": idx,

            # cout DCE sur tout le contour
            "k_cost": costs,
            "k_cost_norm": costs_norm,

            # courbure géodésique
            "geodesic_curv": kappa_g,
            "angles_tot": theta_res,
            "angles_int": beta_res,

            # Courbures sur tout le bassin : non normalisées
            "gaussian_curv": gaussian_curv,
            "mean_curv": mean_curv,
            "shapeIndex": shapeIndex,
            "curvedness": curvedness,

            # Courbures sur tout le bassin : normalisées
            "gaussian_curv_norm": gaussian_curv_norm,
            "mean_curv_norm": mean_curv_norm,
            "shapeIndex_norm": shapeIndex_norm,
            "curvedness_norm": curvedness_norm,

            # Courbures sur le contour : non normalisées
            "gaussian_curv_boundary": gaussian_curv_boundary,
            "mean_curv_boundary": mean_curv_boundary,
            "shapeIndex_boundary": shapeIndex_boundary,
            "curvedness_boundary": curvedness_boundary,

            # Courbures sur le contour : normalisées
            "gaussian_curv_norm_boundary": gaussian_curv_norm_boundary,
            "mean_curv_norm_boundary": mean_curv_norm_boundary,
            "shapeIndex_norm_boundary": shapeIndex_norm_boundary,
            "curvedness_norm_boundary": curvedness_norm_boundary,
        })

        gaussian_curv_norm_all[idx] = gaussian_curv_norm_boundary
        mean_curv_norm_all[idx] = mean_curv_norm_boundary
        curvedness_norm_all[idx] = curvedness_norm_boundary
        shapeIndex_norm_all[idx] = shapeIndex_norm_boundary
        k_cost_all[idx] = costs
        k_cost_norm_all[idx] = costs_norm
        all_borders[idx] = label

        # ============================================================
        # Générer les figures du bassin
        # ============================================================

        plot = splt.plot_mesh(
            {
                "vertices": basin.vertices,
                "faces": basin.faces,
            },
            None,
            None,
            caption=False,
        )

        # Affichage des arêtes du maillage
        edge_vertices = basin.vertices[basin.edges_unique]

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
                hoverinfo="skip",
            )
        )

        # ============================================================
        # Variables à représenter sur le contour
        # ============================================================

        titles = [
            "gaussian_curv_norm",
            "mean_curv_norm",
            "shapeIndex_norm",
            "curvdness_norm",
            "geodesic_curv",
            "dce_cost",
            "dce_cost_norm",
            "gaussian_curv",
            "mean_curv",
            "shapeIndex",
            "curvdness",
        ]

        values = [
            gaussian_curv_norm_boundary,
            mean_curv_norm_boundary,
            shapeIndex_norm_boundary,
            curvedness_norm_boundary,
            kappa_g,
            costs,
            costs_norm,
            gaussian_curv_boundary,
            mean_curv_boundary,
            shapeIndex_boundary,
            curvedness_boundary,
        ]

        colorscales = [
            "Portland",
            "Portland",
            "Portland",
            "Portland",
            "Portland",
            "Turbo",
            "Turbo",
            "Portland",
            "Portland",
            "Portland",
            "Portland",
        ]

        # Coordonnées des sommets du contour
        all_pts = basin.vertices[loop]

        # ============================================================
        # Export des figures
        # ============================================================

        output_dir = (
            f"/envau/work/meca/users/2025_laffite.z/code/these/"
            f"benchmark/res/test_dce/derivatives/subjects/"
            f"{sub}/03_plots/dce/distrib/basins"
        )

        os.makedirs(output_dir, exist_ok=True)

        for title, value, colorscale in zip(
            titles, values, colorscales
        ):

            value = np.asarray(value).ravel()

            # Figure indépendante
            fig = go.Figure(plot)

            # Hover personnalisé
            hover_k = [
                f"{title}: {v:.5f}<br>"
                f"Vertex local: {i}<br>"
                f"Vertex global: {idx[i]}"
                for i, v in enumerate(value)
            ]

            fig.add_trace(
                go.Scatter3d(
                    x=all_pts[:, 0],
                    y=all_pts[:, 1],
                    z=all_pts[:, 2],
                    mode="markers",
                    marker=dict(
                        size=4,
                        color=value,
                        colorscale=colorscale,
                        showscale=True,
                        colorbar=dict(
                            title=title,
                        ),
                    ),
                    text=hover_k,
                    hoverinfo="text",
                    showlegend=False,
                    name=title,
                )
            )

            fig.update_layout(
                title=f"Subject {sub} | Basin {label} | {title}",
                scene=dict(
                    aspectmode="data",
                ),
            )

            fig.write_html(
                f"{output_dir}/{sub}_{label}_{title}.html"
            )

    pd.DataFrame(results).to_csv(f"/envau/work/meca/users/2025_laffite.z/code/these/benchmark/res/test_dce/derivatives/subjects/{sub}/02_statistics/dce/{sub}_distrib_basins.tsv", sep="\t", index=False)

    output_dir = (
        f"/envau/work/meca/users/2025_laffite.z/code/these/"
        f"benchmark/res/test_dce/derivatives/subjects/"
        f"{sub}/03_plots/dce/distrib/all"
    )
    os.makedirs(output_dir, exist_ok=True)

    # Sommets de contour de tous les bassins
    border_idx = np.flatnonzero(~np.isnan(all_borders))
    border_pts = vertices[border_idx]
    border_labels = all_borders[border_idx].astype(int)

    # ============================================================
    # 1) Contours de tous les bassins avec leurs valeurs
    # ============================================================
    titles = [
        "gaussian_curv_norm_boundary",
        "mean_curv_norm_boundary",
        "curvedness_norm_boundary",
        "shapeIndex_norm_boundary",
        "dce_cost",
        "dce_cost_norm",
    ]

    values = [
        gaussian_curv_norm_all,
        mean_curv_norm_all,
        curvedness_norm_all,
        shapeIndex_norm_all,
        k_cost_all,
        k_cost_norm_all,
    ]

    colorscales = ["Portland", "Portland", "Portland", "Portland", "Turbo", "Turbo"]

    for title, value, colorscale in zip(titles, values, colorscales):

        vals = value[border_idx]

        q1 = np.nanpercentile(vals, 25)
        q3 = np.nanpercentile(vals, 75)

        if np.nanmin(vals) < 0:
            m = max(abs(q1), abs(q3))
            cmin, cmax = -m, m
        else:
            cmin, cmax = np.nanmin(vals), q3

        fig = splt.plot_mesh(
            {"vertices": vertices, "faces": faces},
            None,
            None,
            caption=False,
        )

        hover_k = [
            f"{title}: {v:.5f}<br>Basin: {b}<br>Vertex global: {g}"
            for v, b, g in zip(vals, border_labels, border_idx)
        ]

        fig.add_trace(
            go.Scatter3d(
                x=border_pts[:, 0],
                y=border_pts[:, 1],
                z=border_pts[:, 2],
                mode="markers",
                marker=dict(
                    size=4,
                    color=vals,
                    colorscale=colorscale,
                    cmin=cmin,
                    cmax=cmax,
                    showscale=True,
                    colorbar=dict(title=title),
                ),
                text=hover_k,
                hoverinfo="text",
                showlegend=False,
                name=title,
            )
        )

        fig.update_layout(
            title=f"Subject {sub} | All basins | {title}",
            scene=dict(aspectmode="data"),
        )

        fig.write_html(f"{output_dir}/{sub}_{title}_all_boundaries.html")


    # ============================================================
    # 2) Textures sur le mesh entier + contours en noir
    # ============================================================
    titles = [
        "gaussian_curv",
        "mean_curv",
        "curvedness",
        "shapeIndex",
    ]

    values = [
        gaussian_curv_all,
        mean_curv_all,
        curvedness_all,
        shapeIndex_all,
    ]

    hover_borders = [
        f"Basin: {b}<br>Vertex global: {g}"
        for b, g in zip(border_labels, border_idx)
    ]


    for title, value in zip(titles, values):

        q1 = np.nanpercentile(value, 25)
        q3 = np.nanpercentile(value, 75)

        if np.nanmin(value) < 0:
            m = max(abs(q1), abs(q3))
            cmin, cmax = -m, m
        else:
            cmin, cmax = np.nanmin(value), q3

        plot = splt.plot_mesh(
            {"vertices": vertices, "faces": faces},
            {"values": value, "mode": "vertex",  "cmin": cmin, "cmax": cmax},
            {"colorscale": "Portland", "colorbar_label": title},
            caption=False,
        )

        plot.add_trace(
            go.Scatter3d(
                x=border_pts[:, 0],
                y=border_pts[:, 1],
                z=border_pts[:, 2],
                mode="markers",
                marker=dict(size=3, color="black"),
                text=hover_borders,
                hoverinfo="text",
                showlegend=False,
                name="Basin boundaries",
            )
        )

        plot.update_layout(
            title=f"Subject {sub} | {title}",
            scene=dict(aspectmode="data"),
        )

        plot.write_html(f"{output_dir}/{sub}_{title}_all_basins.html")