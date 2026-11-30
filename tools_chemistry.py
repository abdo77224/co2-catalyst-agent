"""Outils chimiques de l'agent CO2RR : Catalysis-Hub, score de Sabatier, structures ASE.

Sur Google Colab, installer d'abord les dépendances :
    !pip install ase requests
"""

import math
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeout

import requests
from ase.build import fcc111
from ase.data import atomic_numbers, reference_states

CATALYSIS_HUB_URL = "http://api.catalysis-hub.org/graphql"
TIMEOUT_API_SECONDES = 5
E_OPTIMUM_EV = -0.67      # Optimum de Sabatier pour l'adsorption de CO (eV)
SIGMA_SABATIER_EV = 0.35  # Largeur de la gaussienne (eV)

# Jeu de données de secours : énergies d'adsorption de CO (eV) sur des surfaces (111)
# de métaux, valeurs représentatives issues de calculs DFT publiés (ordres de grandeur
# de la littérature CO2RR, de type RPBE/BEEF-vdW).
DONNEES_SECOURS: list[dict] = [
    {"formule": "Cu", "facette": "111", "energie_adsorption": -0.67, "adsorbat": "CO", "source": "fallback"},
    {"formule": "Au", "facette": "111", "energie_adsorption": -0.10, "adsorbat": "CO", "source": "fallback"},
    {"formule": "Ag", "facette": "111", "energie_adsorption": -0.12, "adsorbat": "CO", "source": "fallback"},
    {"formule": "Zn", "facette": "0001", "energie_adsorption": -0.05, "adsorbat": "CO", "source": "fallback"},
    {"formule": "Pd", "facette": "111", "energie_adsorption": -1.40, "adsorbat": "CO", "source": "fallback"},
    {"formule": "Pt", "facette": "111", "energie_adsorption": -1.30, "adsorbat": "CO", "source": "fallback"},
    {"formule": "Ni", "facette": "111", "energie_adsorption": -1.30, "adsorbat": "CO", "source": "fallback"},
    {"formule": "Rh", "facette": "111", "energie_adsorption": -1.55, "adsorbat": "CO", "source": "fallback"},
    {"formule": "Ir", "facette": "111", "energie_adsorption": -1.60, "adsorbat": "CO", "source": "fallback"},
    {"formule": "Co", "facette": "0001", "energie_adsorption": -1.25, "adsorbat": "CO", "source": "fallback"},
    {"formule": "Ru", "facette": "0001", "energie_adsorption": -1.30, "adsorbat": "CO", "source": "fallback"},
    {"formule": "Sn", "facette": "100", "energie_adsorption": -0.30, "adsorbat": "CO", "source": "fallback"},
]


def _requete_graphql(adsorbat_etoile: str, premiers: int) -> list[dict]:
    """Interroge Catalysis-Hub pour un adsorbat donné (ex. 'COstar') et normalise les résultats."""
    requete = """
    {
      reactions(first: %d, products: "~%s") {
        edges {
          node {
            surfaceComposition
            chemicalComposition
            facet
            reactionEnergy
            reactants
            products
          }
        }
      }
    }
    """ % (premiers, adsorbat_etoile)

    reponse = requests.post(
        CATALYSIS_HUB_URL,
        json={"query": requete},
        timeout=TIMEOUT_API_SECONDES,
    )
    reponse.raise_for_status()
    donnees = reponse.json()
    aretes = donnees.get("data", {}).get("reactions", {}).get("edges", [])

    resultats = []
    for arete in aretes:
        noeud = arete.get("node") or {}
        energie = noeud.get("reactionEnergy")
        formule = noeud.get("surfaceComposition") or noeud.get("chemicalComposition")
        if energie is None or not formule:
            continue
        resultats.append(
            {
                "formule": str(formule),
                "facette": str(noeud.get("facet") or "inconnue"),
                "energie_adsorption": float(energie),
                "adsorbat": adsorbat_etoile.replace("star", ""),
                "source": "catalysis-hub",
            }
        )
    return resultats


def _interroger_api(limite: int, marge: int) -> list[dict]:
    """Lance les requêtes CO et CO2 en parallèle avec un délai global strict."""
    executeur = ThreadPoolExecutor(max_workers=2)
    try:
        futurs = [
            executeur.submit(_requete_graphql, adsorbat, limite * marge)
            for adsorbat in ("COstar", "CO2star")
        ]
        resultats: list[dict] = []
        for futur in futurs:
            resultats.extend(futur.result(timeout=TIMEOUT_API_SECONDES))
        return resultats
    finally:
        executeur.shutdown(wait=False)


def rechercher_catalyseurs_catalysishub(limite: int = 10, exclus: list[str] | None = None) -> list[dict]:
    """Récupère des surfaces catalytiques et leur reactionEnergy pour CO/CO2.

    Utilise l'API GraphQL de Catalysis-Hub. Si l'API échoue ou dépasse 5 secondes,
    bascule sur le jeu de données réel de secours intégré.

    Args:
        limite: nombre maximal de candidats retournés.
        exclus: formules à exclure (insensible à la casse).

    Returns:
        Liste de dictionnaires : formule, facette, energie_adsorption, adsorbat, source.
    """
    exclus_normalises = {e.strip().lower() for e in (exclus or [])}

    try:
        bruts = _interroger_api(limite, marge=5)
        candidats: list[dict] = []
        formules_vues: set[str] = set()
        for c in bruts:
            cle = c["formule"].lower()
            if cle in exclus_normalises or cle in formules_vues:
                continue
            formules_vues.add(cle)
            candidats.append(c)
            if len(candidats) >= limite:
                break
        if candidats:
            return candidats
    except (requests.RequestException, FuturesTimeout, ValueError, KeyError, TypeError, AttributeError):
        pass

    secours = [c.copy() for c in DONNEES_SECOURS if c["formule"].lower() not in exclus_normalises]
    return secours[:limite]


def calculer_score_sabatier(energie_adsorption: float) -> float:
    """Score de Sabatier entre 0 et 1 : gaussienne centrée sur l'optimum de -0.67 eV."""
    ecart = float(energie_adsorption) - E_OPTIMUM_EV
    score = math.exp(-(ecart ** 2) / (2 * SIGMA_SABATIER_EV ** 2))
    return round(max(0.0, min(1.0, score)), 6)


def _parametre_maille_fcc(symbole_metal: str) -> float:
    """Détermine le paramètre de maille fcc (Å), y compris pour les métaux non fcc,
    en conservant la distance entre plus proches voisins de la structure de référence."""
    if symbole_metal not in atomic_numbers:
        raise ValueError(f"Symbole chimique inconnu : '{symbole_metal}'")

    ref = reference_states[atomic_numbers[symbole_metal]]
    if ref is None or "a" not in ref:
        raise ValueError(f"Aucune structure de référence ASE pour '{symbole_metal}'")

    symetrie = ref.get("symmetry")
    a = float(ref["a"])
    if symetrie == "fcc":
        return a
    if symetrie == "bcc":
        distance_voisins = a * math.sqrt(3) / 2
    elif symetrie == "hcp":
        distance_voisins = a
    else:
        distance_voisins = a / math.sqrt(2)
    return distance_voisins * math.sqrt(2)


def generer_structure_ase(symbole_metal: str) -> dict:
    """Génère une surface fcc(111) (slab 2x2x3, 10 Å de vide) avec ASE.

    Returns:
        dict : symbole, nombre_atomes, parametre_maille (Å), dimensions_cellule (Å),
        positions (liste de [x, y, z]).
    """
    a = _parametre_maille_fcc(symbole_metal)
    surface = fcc111(symbole_metal, size=(2, 2, 3), a=a, vacuum=10.0)
    return {
        "symbole": symbole_metal,
        "nombre_atomes": len(surface),
        "parametre_maille": round(a, 4),
        "dimensions_cellule": [round(float(x), 4) for x in surface.cell.lengths()],
        "positions": surface.get_positions().round(4).tolist(),
    }


if __name__ == "__main__":
    print("=== Test 1 : rechercher_catalyseurs_catalysishub ===")
    candidats = rechercher_catalyseurs_catalysishub(limite=5, exclus=["Au"])
    for c in candidats:
        print(f"  {c['formule']:<8} ({c['facette']:<6}) E = {c['energie_adsorption']:+.3f} eV  [{c['source']}]")

    print("\n=== Test 2 : calculer_score_sabatier ===")
    for e in (-0.67, -0.30, -1.30, 0.0):
        print(f"  E = {e:+.2f} eV -> score = {calculer_score_sabatier(e):.4f}")

    print("\n=== Test 3 : generer_structure_ase ===")
    for metal in ("Cu", "Zn"):
        info = generer_structure_ase(metal)
        print(f"  {info['symbole']}: {info['nombre_atomes']} atomes, "
              f"a = {info['parametre_maille']} Å, cellule = {info['dimensions_cellule']}")