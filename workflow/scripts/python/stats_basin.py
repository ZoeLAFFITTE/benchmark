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


def convexity(vol_obj, vol_convex):
    """
    Calcule la convexité volumique d'un objet.
    Volume de l'objet / volume de son enveloppe convexe.
    Sa valeur est comprise entre 0 et 1.
    ==> La proportion de creux et de concavités. Si le bassin a beaucoup de bras ou de renfoncements, ce score baisse.
    ==> basin


    Parameters
    ----------
    vol_obj : float
        Volume de l'objet.
    vol_convex : float
        Volume de l'enveloppe convexe de l'objet.


    Returns
    -------
    _ : float
        Indicateur de convexité (vol_obj / vol_convex).
        Plus la valeur est proche de 1, plus l'objet est proche d'une forme convexe.
    """

    return vol_obj / vol_convex


def sphericity(vol_obj, surf_obj):
    """
    Calcule la sphéricité d'un objet, sphéricité de Wadell : 1 pour une sphère, < 1 sinon
    Compare la forme d'un objet à celle d'une sphère parfaite.
    ψ = π^(1/3) * (6V)^(2/3) / S
    où V est le volume de l'objet et S sa surface.
    ==> L'écart par rapport à une sphère parfaite (1 = sphère, proche de 0 = forme très étirée ou ramifiée).
     ==> basin

    Parameters
    ----------
    vol_obj : float
        Volume de l'objet.
    surf_obj : float
        Surface de l'objet.


    Returns
    -------
    psi : float
        Sphéricité de l'objet. Elle vaut 1 pour une sphère parfaite.
    """
    a = math.pi ** (1 / 3)
    b = (6 * vol_obj) ** (2 / 3)
    psi = (a * b) / surf_obj
    return psi


def packing(surf_obj, surf_convex):
    """
    Calcule l'indice de gyrification.
    Surface de l'objet / surface de son enveloppe convexe.
     ==> basin

    Parameters
    ----------
    surf_obj : float
        Surface de l'objet.
    surf_convex : float
        Surface de l'enveloppe convexe.


    Returns
    -------
    _: float
        Valeur du rapport surf_obj / surf_convex.
        Un résultat proche de 1 indique un objet dont la surface est proche
        de celle de son enveloppe convexe.
    """
    return surf_obj / surf_convex


def perimeter(obj):
    """
    Périmètre du contour d'un mesh triangulé ouvert :
    somme des longueurs 3D des arêtes appartenant à une seule face.
    ==> contour
    """
    # nombre de faces par arête unique
    counts = np.bincount(obj.edges_unique_inverse, minlength=len(obj.edges_unique))
    boundary = counts == 1

    boundaries = stop.mesh_boundary(obj)
    print(len(boundaries), [len(b) for b in boundaries])

    print(obj.edges_unique_length[boundary].sum())

    # longueurs déjà calculées par trimesh
    return obj.edges_unique_length[boundary].sum()


def closed_mesh(open_obj, closed_obj):
    # patch = faces ajoutées par la fermeture
    patch_faces = closed_obj.faces[len(open_obj.faces) :]
    surf = trimesh.Trimesh(closed_obj.vertices, patch_faces, process=False)
    surf.remove_unreferenced_vertices()

    return surf


def elongation_boundary(surf_closed, open_obj, closed_obj):
    """
    ER = diamètre du cercle de même aire / Lmax, calculé sur la fermeture.
    ==> contour
    """

    # Lmax : distance maximale entre deux sommets de l'enveloppe convexe
    surf_convex = surf_closed.convex_hull
    Lmax = pdist(surf_convex.vertices).max()
    #area_closed = surf_closed.area
    area_closed = closed_obj.area - open_obj.area

    return 2 * np.sqrt(area_closed / np.pi) / Lmax


def sinuosity(open_obj, surf_closed, closed_obj):
    """
    P / (2*sqrt(pi*A)) : 1 pour un cercle, > 1 sinon.
    P = périmètre du bord du mesh ouvert, A = aire de la fermeture.
    ==> contour
    """

    P = perimeter(open_obj)
    #A = surf_closed.area
    A = closed_obj.area - open_obj.area

    return P / (2 * np.sqrt(np.pi * A))


def inertia_shape(closed_obj):
    """
    Elongation et flatness à partir des moments principaux d'inertie
    ==> basin
    """
    comp, _ = trimesh.inertia.principal_axis(closed_obj.moment_inertia)
    c = np.sort(comp)  # c[0] <= c[1] <= c[2]

    elongation = c[2] / c[0]
    flatness = c[1] / c[0]

    return elongation, flatness


def geodesic_matrix(solver, global_to_local, vertices, contour, cache):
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
            d = length(solver, global_to_local, vertices, u, v, cache)
            D[a_pos, b_pos] = D[b_pos, a_pos] = d

    return D



def k_mean_contour(solver, global_to_local, vertices, contour, cache=None):
    """
    Calcule le coût DCE moyen de chaque sommet du contour,
    en considérant tous les autres sommets comme successeur potentiel.

    Aucun sommet n'est effectivement supprimé.

    Retourne :
        k_mean : tableau de taille n, aligné sur le contour.
    """

    if cache is None:
        cache = {}

    n = len(contour)

    if n < 3:
        return np.full(n, np.nan)

    # Matrice des distances géodésiques entre tous les sommets.
    D = geodesic_matrix(
        solver, global_to_local, vertices, contour, cache
    )

    k_mean = np.full(n, np.nan)

    for i in range(n):

        prev = (i - 1) % n

        # Distance entre le sommet précédent et i.
        a = D[prev, i]

        vals = []

        for j in range(n):

            # Exclusion des triplets dégénérés.
            if j == i or j == prev:
                continue

            # Distances géodésiques.
            b = D[i, j]
            c = D[prev, j]

            # Même limitation que dans le DCE.
            c = min(c, a + b)

            if not np.isfinite(a + b) or not np.isfinite(c):
                continue

            if c <= 0:
                continue

            # Coût DCE.
            k = (a + b) / np.sqrt(c)

            vals.append(k)

        if vals:
            k_mean[i] = np.mean(vals)

    valid = k_mean[np.isfinite(k_mean)]
    if len(valid) == 0:
        return k_mean, np.nan, np.nan, np.nan, np.nan, np.nan

    mean_k_mean = np.mean(valid)
    k_std = np.std(valid)
    k_median = np.median(valid)
    k_min = np.min(valid)
    k_max = np.max(valid)    

    return k_mean, mean_k_mean, k_std, k_median, k_min, k_max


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

    sub = str(snakemake.wildcards.sub).strip()
    test = str(snakemake.wildcards.test).strip()
    side = str(snakemake.wildcards.side).strip()

    vertices = white_mesh.vertices
    faces = white_mesh.faces
    n_vertices = len(vertices)

    results = []
    mesh_area = white_mesh.area
    mesh_vol = white_mesh.volume
    mesh_hull = white_mesh.convex_hull
    IG = packing(mesh_area, mesh_hull.area)

    # ---- buffers pour les plots globaux ----
    #basin_traces = []   # (label, pts, k_values, angles_deg, test_feature)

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

        closed_basin, nb_verts_added = stop.close_mesh(basin)
        trimesh.repair.fix_normals(closed_basin)
        trimesh.repair.fill_holes(closed_basin)
        print(closed_basin.is_watertight, closed_basin.is_winding_consistent, closed_basin.volume, closed_basin.area)
        
        #solveur potpourri3d
        solver, global_to_local = build_geodesic_solver(
            white_mesh.vertices, white_mesh.faces, region
        )
        loop = max(stop.mesh_boundary(basin), key=len)
        pts = np.asarray(basin.vertices)[loop]
        contour = indices[loop]

        # # Calcul des K moyens
        # k_values, k_contour_mean, k_contour_std, k_contour_median, k_contour_min, k_contour_max = k_mean_contour(
        #     solver,
        #     global_to_local,
        #     white_mesh.vertices,
        #     contour
        # )

        ###MÉTRIQUES AU NIVEAU DU BASSIN
        basin_area = basin.area
        basin_hull = basin.convex_hull
        basin_height = np.max(dpf_star[indices]) - np.min(dpf_star[indices])
        closed_basin_hull = closed_basin.convex_hull

        ###MÉTRIQUES AU NIVEAU DU CONTOUR
        surf_closed = closed_mesh(basin, closed_basin)
        contour_perimeter = perimeter(basin)

        #contour_area = surf_closed.area
        contour_area = closed_basin.area - basin.area
        contour_elongation = elongation_boundary(surf_closed, basin, closed_basin)
        contour_sinuosity = sinuosity(basin, surf_closed, closed_basin)

        # CALCUL DES MÉTRIQUES QUI ONT BESOINS DU VOLUME
        closed_ok = closed_basin.is_watertight
        if closed_ok:
            if closed_basin.volume < 0:
                closed_basin.invert()
            basin_vol = closed_basin.volume
            elongation, flatness = inertia_shape(closed_basin)
            basin_sphericity = sphericity(basin_vol, closed_basin.area)
            basin_convexity = convexity(basin_vol, closed_basin_hull.volume)
        else:
            print(f"basin {label}: mesh fermé non watertight, métriques volumiques = nan")
            basin_vol = elongation = flatness = basin_sphericity = basin_convexity = np.nan

        results.append({
            "method": "DCE",
            "subject": sub,
            "side": side,
            "test": test,
            "mesh_area": mesh_area,
            "mesh_vol": mesh_vol,
            "IG": IG,
            "basin": label,
            "dpf_threshold": threshold,
            "basin_area": basin_area,
            "basin_volume": basin_vol,
            "basin_height": basin_height,
            "basin_packing": packing(closed_basin.area, closed_basin_hull.area),
            "basin_elongation": elongation,
            "basin_flatness": flatness,
            "basin_sphericity": basin_sphericity,
            "basin_convexity": basin_convexity,
            "boundary_area": contour_area,
            "boundary_perimeter": contour_perimeter,
            "boundary_elongation": contour_elongation,
            "boundary_sinuosity": contour_sinuosity,
        })

        # basin_traces.append({
        #     "label": label,
        #     "pts": pts,
        #     "k_values": k_values,
        #     "H": test_feature,
        # })
    
    pd.DataFrame(results).to_csv(snakemake.output.results_tsv, sep="\t", index=False)
    #/run/user/3174824/gvfs/smb-share:server=envau_cifs.intlocal.univ-amu.fr,share=work/meca/users/2025_laffite.z/code/these/benchmark/res/test_dce/derivatives/all_stats_basin.tsv

    # # ---- plots globaux : une figure par métrique ----

    # all_pts = np.vstack([t["pts"] for t in basin_traces])
    # all_lab = np.concatenate([[t["label"]] * len(t["pts"]) for t in basin_traces])

    # # --- création de la figure de base (à garder !) ---
    # plot = splt.plot_mesh(
    #     {
    #         "vertices": white_mesh.vertices,
    #         "faces": white_mesh.faces,
    #     },
    #     {
    #         "values": None,
    #         "mode": "vertex",
    #     },
    #     None,
    #     caption=False,
    # )

    # edge_vertices = white_mesh.vertices[white_mesh.edges_unique]
    # coords = np.full((len(edge_vertices), 3, 3), np.nan)
    # coords[:, :2, :] = edge_vertices

    # plot.add_trace(
    #     go.Scatter3d(
    #         x=coords[:, :, 0].ravel(),
    #         y=coords[:, :, 1].ravel(),
    #         z=coords[:, :, 2].ravel(),
    #         mode="lines",
    #         line={"color": "black", "width": 1},
    #         showlegend=False,
    #     )
    # )

    # # --- ensuite seulement : specs + boucle des plots ---
    
    # # Plot 1 : courbure H / Plot 2 : angles / Plot 3 : k moyen
    # # Couleur = valeur normalisée par bassin, graduation = plage physique
    # specs = [
    #     # (clé, titre, colorscale, symétrique autour de 0, fichier de sortie)
    #     ("H", "H", "Portland", True, snakemake.output.curv_plot),
    #     ("k_values", "k (mean)", "Turbo", False, snakemake.output.k_plot),
    # ]

    # for key, title, colorscale, symmetric, out_path in specs:

    #     # bornes physiques de chaque bassin
    #     if symmetric:
    #         hi = np.array([np.nanmax(np.abs(t[key])) for t in basin_traces], dtype=float)
    #         lo = -hi
    #         cmin, cmax = -1, 1
    #     else:
    #         lo = np.array([np.nanmin(t[key]) for t in basin_traces], dtype=float)
    #         hi = np.array([np.nanmax(t[key]) for t in basin_traces], dtype=float)
    #         cmin, cmax = 0, 1

    #     # valeurs normalisées par bassin + hover avec valeurs physiques
    #     colors = []
    #     hover_k = []
    #     for t, l, h in zip(basin_traces, lo, hi):
    #         v = np.asarray(t[key], dtype=float)
    #         if symmetric:
    #             norm = v / h if h > 0 else np.zeros_like(v)
    #         else:
    #             norm = (v - l) / (h - l) if h > l else np.zeros_like(v)
    #         colors.append(norm)
    #         hover_k += [
    #             f"basin {t['label']}<br>{title} = {x:.3g}"
    #             f"<br>normalisé = {n:.2f}"
    #             f"<br>plage bassin : [{l:.3g}, {h:.3g}]"
    #             for x, n in zip(v, norm)
    #         ]
    #     colors = np.concatenate(colors)

    #     # graduation : plage des valeurs physiques pour chaque niveau de couleur
    #     tickvals = np.linspace(cmin, cmax, 5)
    #     ticktext = []
    #     for p in tickvals:
    #         vals = p * hi if symmetric else lo + p * (hi - lo)
    #         a, b = np.nanmin(vals), np.nanmax(vals)
    #         if np.isclose(a, b):
    #             ticktext.append(f"{p:+.1f} : {a:.2g}")
    #         else:
    #             ticktext.append(f"{p:+.1f} : [{a:.2g} ; {b:.2g}]")

    #     fig = go.Figure(plot)
    #     fig.add_trace(
    #         go.Scatter3d(
    #             x=all_pts[:, 0],
    #             y=all_pts[:, 1],
    #             z=all_pts[:, 2],
    #             mode="markers",
    #             marker=dict(
    #                 size=4,
    #                 color=colors,
    #                 colorscale=colorscale,
    #                 cmin=cmin,
    #                 cmax=cmax,
    #                 colorbar=dict(
    #                     title=f"{title}<br>(normalisé par bassin)",
    #                     tickmode="array",
    #                     tickvals=tickvals,
    #                     ticktext=ticktext,
    #                 ),
    #             ),
    #             text=hover_k,
    #             hoverinfo="text+x+y+z",
    #             showlegend=False,
    #         )
    #     )
    #     fig.write_html(out_path)
    #     print(f"{key} plot saved: {out_path}")