import argparse

def parse_args():
    parser = argparse.ArgumentParser(
        description="Génère une vue de dessus simplifiée de la Voie lactée."
    )
    parser.add_argument(
        "-o", "--output",
        default="voie_lactee_personnalisable.pdf",
        help="Fichier de sortie, PDF ou image selon l'extension.",
    )
    parser.add_argument(
        "--no-object-labels",
        "--no-labels",
        "--sans-labels-objets",
        action="store_true",
        help="Masque les labels des nébuleuses et des étoiles, mais garde le label du Soleil.",
    )
    parser.add_argument(
        "--show-star-labels",
        action="store_true",
        help="Affiche les labels des étoiles brillantes.",
    )
    parser.add_argument(
        "--solar-neighborhood",
        "--local",
        "--voisinage-solaire",
        action="store_true",
        help="Affiche seulement l'environnement autour du Soleil avec les principales étoiles visibles à l'oeil nu.",
    )
    parser.add_argument(
        "--local-zoom",
        "--zoom-local",
        choices=("normal", "close", "nebulae"),
        default="normal",
        help="Niveau de zoom pour la vue locale : normal, close pour les étoiles proches, ou nebulae.",
    )
    parser.add_argument(
        "--local-close",
        "--voisinage-solaire-proche",
        action="store_true",
        help="Raccourci pour --solar-neighborhood --local-zoom close.",
    )
    parser.add_argument(
        "--local-nebulae",
        "--voisinage-nebuleuses",
        action="store_true",
        help="Raccourci pour --solar-neighborhood --local-zoom nebulae.",
    )
    return parser.parse_args()


args = parse_args()

OUT = args.output

# Options
if args.local_close:
    LOCAL_ZOOM_LEVEL = "close"
elif args.local_nebulae:
    LOCAL_ZOOM_LEVEL = "nebulae"
else:
    LOCAL_ZOOM_LEVEL = args.local_zoom

ZOOM_LOCAL = (
    args.solar_neighborhood
    or args.local_close
    or args.local_nebulae
    or args.local_zoom != "normal"
)
SHOW_STAR_LABELS = (args.show_star_labels or LOCAL_ZOOM_LEVEL == "close") and not args.no_object_labels
SHOW_NEBULA_LABELS = not args.no_object_labels

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

# Échelle : 1 unité = 1 kly = 1000 années-lumière
R_DISK = 50
R_SUN = 26.7
ARM_WIDTH = 3.0

fig, ax = plt.subplots(figsize=(9, 9))
ax.set_aspect("equal")

# Position du Soleil dans ce repère simplifié
# Centre galactique = (0,0), Soleil = (0, +26.7)
sun = np.array([0.0, R_SUN])

if ZOOM_LOCAL:
    # Rayon du zoom en kly : 1 kly = 1000 années-lumière.
    local_zoom_radii = {
        "close": 0.12,
        "normal": 1.2,
        "nebulae": 8.0,
    }
    local_zoom_radius = local_zoom_radii[LOCAL_ZOOM_LEVEL]
    ax.set_xlim(sun[0] - local_zoom_radius, sun[0] + local_zoom_radius)
    ax.set_ylim(sun[1] - local_zoom_radius, sun[1] + local_zoom_radius)
    if LOCAL_ZOOM_LEVEL == "close":
        ax.set_title("Voisinage solaire proche — étoiles brillantes visibles à l'œil nu")
    elif LOCAL_ZOOM_LEVEL == "nebulae":
        ax.set_title("Voisinage solaire étendu — principales nébuleuses")
    else:
        ax.set_title("Voisinage solaire — étoiles brillantes visibles à l'œil nu")
else:
    ax.set_xlim(-55, 55)
    ax.set_ylim(-55, 55)
    ax.set_title("Voie lactée — vue de dessus simplifiée")

ax.set_xlabel("kly")
ax.set_ylabel("kly")

# Disque galactique seulement hors zoom
if not ZOOM_LOCAL:
    ax.add_patch(Circle((0, 0), R_DISK, fill=False, linewidth=1.2))
    ax.add_patch(Circle((0, 0), 4, fill=False, linewidth=1.0))
    ax.text(2, 2, "Bulbe / centre", fontsize=9)
elif LOCAL_ZOOM_LEVEL == "nebulae":
    for radius in (2, 4, 6, 8):
        ax.add_patch(Circle(sun, radius, fill=False, linewidth=0.6, alpha=0.18))
        ax.text(sun[0] + radius, sun[1] + 0.1, f"{radius} kly", fontsize=7, alpha=0.55)

def draw_local_spiral_arm(name, y_at_sun, slope=0.18, width=ARM_WIDTH,
                          label_t=0.62, inner_radius=4.5,
                          outer_radius=R_DISK, theta_ref=np.pi / 2,
                          local_only=False, label_pos=None, show_label=True,
                          label_anchor_t=None, label_with_arrow=True):
    """
    Dessine un bras sous forme de spirale logarithmique contrainte localement.

    Repère : centre galactique=(0,0), Soleil=(0,R_SUN).
    y_at_sun fixe la distance locale du bras par rapport au Soleil à x=0.
    - y_at_sun > R_SUN : bras plus externe, typiquement Persée.
    - y_at_sun < R_SUN : bras plus interne, typiquement Sagittaire-Carène.

    La spirale passe par (0, y_at_sun) et sa pente locale dy/dx en ce point
    vaut slope. On préserve donc la géométrie locale, puis on prolonge le bras
    naturellement vers le centre au lieu d'utiliser une parabole globale.
    """
    slope = max(abs(slope), 0.04)

    if local_only:
        theta_start = theta_ref - 0.45
        theta_end = theta_ref + 0.45
    else:
        outward_span = np.log(outer_radius / y_at_sun) / slope
        inward_span = np.log(y_at_sun / inner_radius) / slope
        theta_start = theta_ref - max(outward_span, 0.35)
        theta_end = theta_ref + max(inward_span, 0.35)

    theta = np.linspace(theta_start, theta_end, 900)
    r = y_at_sun * np.exp(-slope * (theta - theta_ref))
    x = r * np.cos(theta)
    y = r * np.sin(theta)

    # Ne garder que la partie plausible dans le disque.
    mask = (r >= inner_radius) & (r <= outer_radius)
    x = x[mask]
    y = y[mask]

    ax.plot(x, y, linewidth=width, alpha=0.35)
    ax.plot(x, y, linewidth=1.0, alpha=0.9)

    if show_label:
        if label_pos is None:
            i = int(label_t * (len(x) - 1))
            label_pos = (x[i], y[i])
        if label_with_arrow:
            anchor_t = label_t if label_anchor_t is None else label_anchor_t
            anchor_i = int(anchor_t * (len(x) - 1))
            ax.annotate(
                name,
                xy=(x[anchor_i], y[anchor_i]),
                xytext=label_pos,
                textcoords="data",
                fontsize=9,
                arrowprops={"arrowstyle": "-", "linewidth": 0.7, "alpha": 0.65},
                bbox={"facecolor": "white", "alpha": 0.55, "edgecolor": "none", "pad": 1.0},
            )
        else:
            ax.text(*label_pos, name, fontsize=9)
    return x, y


def draw_spiral_arms(local_nebulae_view=False):
    # Géométrie locale autour du Soleil :
    # - Persée est dessiné côté externe, environ 6 kly au-dessus du Soleil.
    # - Sagittaire-Carène est dessiné côté interne, environ 6 kly sous le Soleil.
    # - Ces contraintes locales sont ensuite prolongées par des spirales
    #   logarithmiques jusqu'au bulbe pour donner une structure galactique.
    if local_nebulae_view:
        draw_local_spiral_arm("Bras de Persée", R_SUN + 6.0, slope=0.18,
                              label_pos=(1.3, 32.45), label_with_arrow=False)
        draw_local_spiral_arm("Bras local d'Orion\n(éperon)", R_SUN, slope=0.18,
                              width=2.2, local_only=True, label_pos=(-2.8, 28.1),
                              label_with_arrow=False)
        draw_local_spiral_arm("Bras Sagittaire-Carène", R_SUN - 6.0, slope=0.21,
                              label_pos=(-2.7, 20.7), label_with_arrow=False)
        draw_local_spiral_arm("Bras Scutum-Centaurus", R_SUN - 13.0, slope=0.23,
                              label_pos=(-1.8, 19.0), show_label=False,
                              label_with_arrow=False)
    else:
        draw_local_spiral_arm("Bras de Persée", R_SUN + 6.0, slope=0.18,
                              label_pos=(20, -8), label_anchor_t=0.48)
        draw_local_spiral_arm("Bras local d'Orion\n(éperon entre bras)", R_SUN, slope=0.18,
                              width=2.2, local_only=True, label_pos=(-18, 35),
                              label_anchor_t=0.50)
        draw_local_spiral_arm("Bras Sagittaire-Carène\nvers Scutum", R_SUN - 6.0, slope=0.21,
                              label_pos=(-24, -1), label_anchor_t=0.36)
        draw_local_spiral_arm("Bras Scutum-Centaurus", R_SUN - 13.0, slope=0.23,
                              label_pos=(5, 13), label_anchor_t=0.46)


if not ZOOM_LOCAL or LOCAL_ZOOM_LEVEL == "nebulae":
    draw_spiral_arms(local_nebulae_view=ZOOM_LOCAL and LOCAL_ZOOM_LEVEL == "nebulae")


# Soleil
ax.scatter(*sun, s=100, marker="*", label="Soleil")
if ZOOM_LOCAL and LOCAL_ZOOM_LEVEL == "close":
    ax.annotate("Soleil", xy=sun, xytext=(16, 14), textcoords="offset points", fontsize=9)
else:
    ax.text(sun[0] + 0.08, sun[1] + 0.08, "Soleil", fontsize=9)

def galactic_to_top_view(l_deg, b_deg, dist_kly):
    """
    Convertit des coordonnées galactiques l,b + distance
    vers une projection vue de dessus du disque.

    Convention utilisée :
    - depuis le Soleil, l=0 pointe vers le centre galactique
    - l=90 pointe approximativement dans le sens de rotation
    - on projette en ignorant la hauteur z sauf via cos(b)
    """
    l = np.deg2rad(l_deg)
    b = np.deg2rad(b_deg)

    d_plane = dist_kly * np.cos(b)

    dx = d_plane * np.sin(l)
    dy = -d_plane * np.cos(l)

    return sun + np.array([dx, dy])

# Distances en kly, coordonnées galactiques approximatives
bright_stars = [
    # nom, distance kly, l, b
    ("Sirius",          0.0086, 227.23,  -8.89),
    ("Canopus",         0.31,   261.21, -25.29),
    ("Alpha Centauri",  0.0044, 315.73,  -0.68),
    ("Arcturus",        0.0367,  15.14,  69.11),
    ("Vega",            0.0250,  67.45,  19.24),
    ("Capella",         0.0429, 162.59,   4.57),
    ("Rigel",           0.86,   209.24, -25.25),
    ("Betelgeuse",      0.55,   199.79,  -8.96),
    ("Procyon",         0.0115, 213.70,  13.03),
    ("Achernar",        0.139,  290.84, -58.79),
    ("Altair",          0.0167,  47.74,  -8.91),
    ("Aldebaran",       0.065,  180.98, -20.24),
    ("Antares",         0.55,   351.95,  15.06),
    ("Spica",           0.250,  316.11,  50.84),
    ("Pollux",          0.034,  192.23,  23.28),
]

close_label_offsets = {
    "Sirius": (-55, -12),
    "Alpha Centauri": (22, -34),
    "Arcturus": (-48, 18),
    "Vega": (26, 34),
    "Capella": (-50, -22),
    "Procyon": (-60, -2),
    "Altair": (28, 14),
    "Aldebaran": (22, 8),
    "Pollux": (-52, 20),
}

for name, dist_kly, l_deg, b_deg in bright_stars:
    if ZOOM_LOCAL and LOCAL_ZOOM_LEVEL == "close" and dist_kly > local_zoom_radius:
        continue

    pos = galactic_to_top_view(l_deg, b_deg, dist_kly)
    ax.scatter(*pos, s=18)

    if SHOW_STAR_LABELS:
        if ZOOM_LOCAL and LOCAL_ZOOM_LEVEL == "close":
            offset = close_label_offsets.get(name, (8, 8))
            ax.annotate(
                name,
                xy=pos,
                xytext=offset,
                textcoords="offset points",
                fontsize=7,
                arrowprops={"arrowstyle": "-", "linewidth": 0.5, "alpha": 0.45},
            )
        else:
            ax.text(pos[0] + 0.015, pos[1] + 0.015, name, fontsize=7)

local_star_objects = [
    ("M45 Pleiades", 0.445, 166.6, -23.5),
]

for name, dist_kly, l_deg, b_deg in local_star_objects:
    if not ZOOM_LOCAL or LOCAL_ZOOM_LEVEL == "close":
        continue
    if dist_kly > local_zoom_radius:
        continue

    pos = galactic_to_top_view(l_deg, b_deg, dist_kly)
    ax.scatter(*pos, s=45, marker="D")

    if not args.no_object_labels:
        if LOCAL_ZOOM_LEVEL == "nebulae":
            continue
        ax.text(pos[0] - 0.25, pos[1] - 0.03, name, fontsize=7)

# Positions projetées à partir de coordonnées galactiques approximatives.
# Format : nom, distance en kly, longitude galactique l, latitude galactique b, bras associé.
nebulae = [
    ("M42 Orion", 1.34, 209.0, -19.4, "Bras local d'Orion"),
    ("NGC 1499 California", 1.0, 160.6, -12.1, "Bras local d'Orion"),
    ("IC 405 Flaming Star", 1.5, 171.9, -2.2, "Bras local d'Orion"),
    ("Abell 21 Medusa", 1.5, 205.1, 14.2, "Bras local d'Orion"),
    ("B33 Horsehead", 1.5, 207.0, -16.8, "Bras local d'Orion"),
    ("NGC 2264 Christmas Tree", 2.5, 203.0, 2.2, "Bras local d'Orion"),
    ("M45 Pleiades", 0.445, 166.6, -23.5, "Bras local d'Orion"),
    ("NGC 2174 Monkey Head", 6.4, 189.9, 0.5, "Bras local d'Orion"),
    ("M1 Crab", 6.5, 184.6, -5.8, "Bras local d'Orion"),
    ("M8 Lagune", 4.1, 6.0, -1.3, "Bras Sagittaire-Carène"),
    ("M20 Trifide", 5.2, 7.0, -0.3, "Bras Sagittaire-Carène / Scutum"),
    ("M16 Aigle", 5.7, 17.0, 0.8, "Bras Sagittaire-Carène / Scutum"),
    ("M17 Oméga", 5.5, 15.1, -0.7, "Bras Sagittaire-Carène / Scutum"),
    ("NGC 7000 Amérique du Nord", 2.6, 84.6, -0.8, "Bras local d'Orion"),
    ("IC 443 Jellyfish", 5.0, 188.8, 3.1, "Bras local d'Orion"),
    ("NGC 2237 Rosette", 5.0, 206.5, -1.6, "Bras local d'Orion"),
    ("NGC 6960 Veil", 2.1, 73.7, -8.5, "Bras local d'Orion"),
]

nebula_label_offsets = {
    "M42 Orion": (-66, -34),
    "NGC 1499 California": (48, 18),
    "IC 405 Flaming Star": (36, 36),
    "Abell 21 Medusa": (-96, 34),
    "B33 Horsehead": (-104, -6),
    "NGC 2264 Christmas Tree": (-128, 28),
    "M45 Pleiades": (-6, -64),
    "NGC 2174 Monkey Head": (14, -34),
    "M1 Crab": (12, 18),
    "M8 Lagune": (12, 14),
    "M20 Trifide": (18, -14),
    "M16 Aigle": (16, 18),
    "M17 Oméga": (20, -24),
    "NGC 7000 Amérique du Nord": (38, 22),
    "IC 443 Jellyfish": (18, -4),
    "NGC 2237 Rosette": (-118, 20),
    "NGC 6960 Veil": (22, -20),
}

if not ZOOM_LOCAL or LOCAL_ZOOM_LEVEL == "nebulae":
    for name, dist_kly, l_deg, b_deg, arm_name in nebulae:
        if ZOOM_LOCAL and dist_kly > local_zoom_radius:
            continue

        pos = galactic_to_top_view(l_deg, b_deg, dist_kly)
        ax.scatter(*pos, s=35, marker="o")
        if SHOW_NEBULA_LABELS:
            if ZOOM_LOCAL and LOCAL_ZOOM_LEVEL == "nebulae":
                offset = nebula_label_offsets.get(name, (8, 8))
                ax.annotate(
                    name,
                    xy=pos,
                    xytext=offset,
                    textcoords="offset points",
                    fontsize=7,
                    bbox={"facecolor": "white", "alpha": 0.7, "edgecolor": "none", "pad": 1.0},
                    arrowprops={"arrowstyle": "-", "linewidth": 0.5, "alpha": 0.45},
                )
            else:
                ax.text(pos[0] + 0.5, pos[1], name, fontsize=7)

if not ZOOM_LOCAL:
    ax.plot([0, sun[0]], [0, sun[1]], linestyle="--", linewidth=0.8)
    ax.text(-12, 13, "Distance Soleil-centre\n~26–27 kly", fontsize=8)

ax.grid(True, alpha=0.25)
ax.legend(loc="lower right")

if ZOOM_LOCAL:
    if LOCAL_ZOOM_LEVEL == "close":
        note = (
            "Zoom local proche : rayon 0.12 kly, soit 120 années-lumière. "
            "Positions projetées dans le plan galactique à partir de l, b et distance."
        )
    elif LOCAL_ZOOM_LEVEL == "nebulae":
        note = (
            "Zoom nébuleuses : rayon 8 kly autour du Soleil. "
            "Cercles indicatifs centrés sur le Soleil, positions projetées depuis l, b et distance."
        )
    else:
        note = (
            "Zoom local : positions projetées dans le plan galactique à partir de l, b et distance. "
            "Les étoiles hors du plan sont ramenées par cos(b)."
        )
else:
    note = (
        "Schéma pédagogique : les bras de la Voie lactée sont incertains. "
        "Les étoiles visibles sont extrêmement proches du Soleil à cette échelle."
    )

fig.text(0.5, 0.02, note, ha="center", fontsize=8)

plt.tight_layout(rect=[0, 0.04, 1, 1])
plt.savefig(OUT)
print(f"Fichier écrit : {OUT}")
