"""Outils chimiques de l'agent CO2RR : Catalysis-Hub, score de Sabatier, structures ASE,
référentiel physico-chimique objectif des métaux.

Sur Google Colab, installer d'abord les dépendances :
    !pip install ase requests
"""

import os
import json
import math
import re
from concurrent.futures import ThreadPoolExecutor, wait

import requests
from ase.build import fcc111
from ase.data import atomic_numbers, reference_states

CATALYSIS_HUB_URL = "https://api-catalysis-hub.slac.stanford.edu/graphql"
TIMEOUT_API_SECONDES = 20
E_OPTIMUM_EV = -0.67      # Optimum de Sabatier pour l'adsorption de CO (eV)
SIGMA_SABATIER_EV = 0.35  # Largeur de la gaussienne (eV)

# Plage d'énergies d'adsorption physiquement cohérente pour une adsorption gazeuse simple (eV)
ENERGIE_ADSORPTION_MIN_EV = -4.0
ENERGIE_ADSORPTION_MAX_EV = 1.0

SOURCE_REELLE = "catalysis-hub (DFT réel)"
SOURCE_FALLBACK = "fallback (littérature RPBE)"
TYPE_ADSORPTION = "adsorption_verifiee"
TYPE_GENERALE = "reaction_generale"
NON_DOCUMENTE = "non documenté"

# --------------------------------------------------------------------------- #
# Référentiel physico-chimique objectif
# --------------------------------------------------------------------------- #
# Coûts : ordres de grandeur en USD/kg (les cours fluctuent fortement).
# Catégories : "faible" (< ~50 USD/kg), "moyen" (~50 à ~1000 USD/kg), "eleve" (> ~1000 USD/kg).
PROPRIETES_METAUX: dict[str, dict] = {
    "Cu": {
        "cout_usd_kg": 9.0, "categorie_cout": "faible", "abondance": "abondant",
        "stabilite_co2rr": "Stable en conditions cathodiques neutres/basiques ; reconstruction de surface et "
                           "espèces Cu(I) dérivées de l'oxyde ; désactivation par dépôt d'impuretés ; "
                           "évolution de H2 parasite significative.",
    },
    "Au": {
        "cout_usd_kg": 75000.0, "categorie_cout": "eleve", "abondance": "rare",
        "stabilite_co2rr": "Très stable (métal noble), pas de dissolution cathodique ; liaison CO faible "
                           "(produit surtout du CO) ; sensible aux impuretés métalliques déposées.",
    },
    "Ag": {
        "cout_usd_kg": 900.0, "categorie_cout": "moyen", "abondance": "rare",
        "stabilite_co2rr": "Stable en polarisation cathodique ; liaison CO faible (produit surtout du CO) ; "
                           "reconstruction de surface possible ; dissolution aux potentiels anodiques.",
    },
    "Zn": {
        "cout_usd_kg": 3.0, "categorie_cout": "faible", "abondance": "abondant",
        "stabilite_co2rr": "S'oxyde et se dissout facilement aux potentiels peu réducteurs (Pourbaix) ; "
                           "stable en cathodique neutre/basique ; reconstruction de surface ; "
                           "évolution de H2 modérée.",
    },
    "Pd": {
        "cout_usd_kg": 35000.0, "categorie_cout": "eleve", "abondance": "rare",
        "stabilite_co2rr": "Formation d'hydrure PdH en milieu aqueux cathodique ; empoisonnement fort par CO ; "
                           "évolution de H2 parasite.",
    },
    "Pt": {
        "cout_usd_kg": 32000.0, "categorie_cout": "eleve", "abondance": "rare",
        "stabilite_co2rr": "Chimiquement stable mais empoisonnement très marqué par CO ; évolution de H2 "
                           "dominante, ce qui limite la sélectivité CO2RR.",
    },
    "Ni": {
        "cout_usd_kg": 18.0, "categorie_cout": "faible", "abondance": "abondant",
        "stabilite_co2rr": "Empoisonnement fort par CO ; évolution de H2 dominante ; dissolution en milieu acide ; "
                           "formation d'oxydes/hydroxydes en milieu neutre ou basique.",
    },
    "Rh": {
        "cout_usd_kg": 150000.0, "categorie_cout": "eleve", "abondance": "rare",
        "stabilite_co2rr": "Liaison CO très forte (empoisonnement) ; évolution de H2 dominante ; "
                           "bonne stabilité chimique.",
    },
    "Ir": {
        "cout_usd_kg": 160000.0, "categorie_cout": "eleve", "abondance": "rare",
        "stabilite_co2rr": "Liaison CO très forte (empoisonnement) ; évolution de H2 dominante ; "
                           "très bonne stabilité chimique.",
    },
    "Co": {
        "cout_usd_kg": 30.0, "categorie_cout": "faible", "abondance": "modere",
        "stabilite_co2rr": "Oxydation/hydroxydation en milieu aqueux ; dissolution en milieu acide ; "
                           "évolution de H2 dominante ; empoisonnement par CO.",
    },
    "Ru": {
        "cout_usd_kg": 15000.0, "categorie_cout": "eleve", "abondance": "rare",
        "stabilite_co2rr": "Liaison CO forte (empoisonnement) ; évolution de H2 dominante ; "
                           "formation d'oxydes en conditions oxydantes.",
    },
    "Sn": {
        "cout_usd_kg": 30.0, "categorie_cout": "faible", "abondance": "modere",
        "stabilite_co2rr": "Oxydes SnOx réduits in situ sous polarisation cathodique (instabilité de la phase active) ; "
                           "sélectivité formiate ; évolution de H2 limitée (surtension élevée).",
    },
    "Fe": {
        "cout_usd_kg": 0.1, "categorie_cout": "faible", "abondance": "abondant",
        "stabilite_co2rr": "Corrosion en milieu aqueux (oxydation, dissolution) ; évolution de H2 dominante ; "
                           "empoisonnement par CO.",
    },
}

PROPRIETES_INCONNUES: dict = {
    "cout_usd_kg": None,
    "categorie_cout": "inconnu",
    "abondance": "inconnu",
    "stabilite_co2rr": NON_DOCUMENTE,
}

_ORDRE_COUT = {"faible": 0, "moyen": 1, "eleve": 2}
_ORDRE_ABONDANCE = {"abondant": 0, "modere": 1, "rare": 2}

# Non-métaux et gaz : ignorés lors de l'extraction des symboles métalliques d'une formule.
NON_METAUX = {
    "H", "He", "C", "N", "O", "F", "Ne", "P", "S", "Cl", "Ar", "Se", "Br", "Kr", "I", "Xe", "Rn",
}


def _extraire_symboles_metalliques(formule: str) -> list[str]:
    """Extrait les symboles chimiques non gazeux/non-métalliques d'une formule (ordre d'apparition, sans doublon)."""
    symboles: list[str] = []
    for s in re.findall(r"[A-Z][a-z]?", formule or ""):
        if s in atomic_numbers and s != "X" and s not in NON_METAUX and s not in symboles:
            symboles.append(s)
    return symboles


def obtenir_proprietes_metal(formule: str) -> dict:
    """Retourne les propriétés physico-chimiques objectives des métaux d'une formule.

    Pour un alliage, les valeurs agrégées (coût, catégorie, abondance) correspondent au métal
    le plus défavorable parmi ceux documentés. Un métal absent du référentiel est signalé
    "non documenté" : aucune valeur n'est inventée.

    Returns:
        dict : formule, metaux (symbole -> propriétés), metaux_documentes, metaux_non_documentes,
        cout_usd_kg, categorie_cout, abondance, stabilite_co2rr, donnees_completes.
    """
    symboles = _extraire_symboles_metalliques(formule)
    metaux: dict[str, dict] = {}
    for s in symboles:
        metaux[s] = dict(PROPRIETES_METAUX.get(s, PROPRIETES_INCONNUES))

    documentes = [s for s in symboles if s in PROPRIETES_METAUX]
    non_documentes = [s for s in symboles if s not in PROPRIETES_METAUX]

    if documentes:
        cout_max = max(PROPRIETES_METAUX[s]["cout_usd_kg"] for s in documentes)
        categorie = max((PROPRIETES_METAUX[s]["categorie_cout"] for s in documentes), key=_ORDRE_COUT.get)
        abondance = max((PROPRIETES_METAUX[s]["abondance"] for s in documentes), key=_ORDRE_ABONDANCE.get)
    else:
        cout_max, categorie, abondance = None, "inconnu", "inconnu"

    parties_stabilite = [f"{s} : {metaux[s]['stabilite_co2rr']}" for s in symboles]
    stabilite = " | ".join(parties_stabilite) if parties_stabilite else NON_DOCUMENTE

    return {
        "formule": formule,
        "metaux": metaux,
        "metaux_documentes": documentes,
        "metaux_non_documentes": non_documentes,
        "cout_usd_kg": cout_max,
        "categorie_cout": categorie,
        "abondance": abondance,
        "stabilite_co2rr": stabilite,
        "donnees_completes": bool(documentes) and not non_documentes,
    }


# --------------------------------------------------------------------------- #
# Jeu de données de secours
# --------------------------------------------------------------------------- #
# Énergies d'adsorption de CO (eV) sur des surfaces de métaux : valeurs représentatives
# (ordres de grandeur de la littérature CO2RR, type RPBE/BEEF-vdW), non issues d'une
# publication unique. Par construction, ce sont des énergies d'adsorption de CO depuis la
# phase gazeuse ; le pub_id est donc volontairement "non documenté" (aucune référence inventée).
_BASE_SECOURS: list[tuple[str, str, float]] = [
    ("Cu", "111", -0.67), ("Au", "111", -0.10), ("Ag", "111", -0.12), ("Zn", "0001", -0.05),
    ("Pd", "111", -1.40), ("Pt", "111", -1.30), ("Ni", "111", -1.30), ("Rh", "111", -1.55),
    ("Ir", "111", -1.60), ("Co", "0001", -1.25), ("Ru", "0001", -1.30), ("Sn", "100", -0.30),
]

DONNEES_SECOURS: list[dict] = [
    {
        "formule": formule,
        "facette": facette,
        "energie_adsorption": energie,
        "adsorbat": "CO",
        "source": SOURCE_FALLBACK,
        "equation": "CO(g) + * -> CO*",
        "pub_id": "non documenté (fallback)",
        "type_energie": TYPE_ADSORPTION,
    }
    for formule, facette, energie in _BASE_SECOURS
]


# --------------------------------------------------------------------------- #
# Catalysis-Hub
# --------------------------------------------------------------------------- #
def _cles_especes(brut) -> list[str]:
    """Extrait les noms d'espèces d'un champ reactants/products (JSON texte, dict ou liste)."""
    if isinstance(brut, str):
        try:
            brut = json.loads(brut)
        except ValueError:
            return []
    if isinstance(brut, dict):
        return [str(k) for k in brut]
    if isinstance(brut, list):
        return [str(k) for k in brut]
    return []


def _est_adsorption_gazeuse(reactants, products, adsorbat_etoile: str, energie: float) -> bool:
    """Vérifie strictement une adsorption simple depuis la phase gazeuse : A(gas) + * -> A*.

    Conditions cumulatives :
      - `reactants` contient UNIQUEMENT l'espèce gazeuse correspondante (ex. 'COgas') et 'star' :
        toute espèce parasite (H2O, H2, OH, ...) invalide la réaction ;
      - `products` contient UNIQUEMENT l'espèce adsorbée `adsorbat_etoile` (ex. 'COstar') ;
      - l'énergie est physiquement cohérente : -4.0 eV <= energie <= 1.0 eV.
    """
    gaz_attendu = adsorbat_etoile.replace("star", "gas")
    reactifs = sorted(_cles_especes(reactants))
    produits = sorted(_cles_especes(products))

    if reactifs != sorted([gaz_attendu, "star"]):
        return False
    if produits != [adsorbat_etoile]:
        return False
    return ENERGIE_ADSORPTION_MIN_EV <= float(energie) <= ENERGIE_ADSORPTION_MAX_EV


def _construire_equation(noeud: dict) -> str:
    """Utilise l'équation fournie par l'API, sinon la reconstruit depuis reactants/products."""
    equation = noeud.get("Equation") or noeud.get("equation")
    if equation:
        return str(equation)
    reactifs = _cles_especes(noeud.get("reactants"))
    produits = _cles_especes(noeud.get("products"))
    if reactifs and produits:
        return " + ".join(reactifs) + " -> " + " + ".join(produits)
    return NON_DOCUMENTE


def _requete_graphql(adsorbat_etoile: str, premiers: int) -> list[dict]:
    """Interroge Catalysis-Hub pour un adsorbat donné (ex. 'COstar') et normalise les résultats."""
    requete = """
    {
      reactions(first: %d, products: "~%s") {
        edges {
          node {
            pubId
            Equation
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

    cle_api = os.environ.get("CATALYSIS_HUB_API_KEY")
    headers = {"X-API-Key": cle_api} if cle_api else {}

    reponse = requests.post(
        CATALYSIS_HUB_URL,
        json={"query": requete},
        headers=headers,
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
        try:
            energie_ev = float(energie)
        except (TypeError, ValueError):
            continue
        verifiee = _est_adsorption_gazeuse(
            noeud.get("reactants"), noeud.get("products"), adsorbat_etoile, energie_ev
        )
        resultats.append(
            {
                "formule": str(formule),
                "facette": str(noeud.get("facet") or "inconnue"),
                "energie_adsorption": energie_ev,
                "adsorbat": adsorbat_etoile.replace("star", ""),
                "source": SOURCE_REELLE,
                "equation": _construire_equation(noeud),
                "pub_id": str(noeud.get("pubId") or NON_DOCUMENTE),
                "type_energie": TYPE_ADSORPTION if verifiee else TYPE_GENERALE,
            }
        )
    return resultats


def _interroger_api(limite: int, marge: int) -> list[dict]:
    """Lance les requêtes CO et CO2 en parallèle avec une échéance globale stricte.

    Une requête en échec ou hors délai est ignorée ; si les deux échouent, la liste est vide.
    """
    executeur = ThreadPoolExecutor(max_workers=2)
    try:
        futurs = [
            executeur.submit(_requete_graphql, adsorbat, limite * marge)
            for adsorbat in ("COstar", "CO2star")
        ]
        wait(futurs, timeout=TIMEOUT_API_SECONDES)
        resultats: list[dict] = []
        for futur in futurs:
            if not futur.done():
                continue
            try:
                resultats.extend(futur.result())
            except (requests.RequestException, ValueError, KeyError, TypeError, AttributeError):
                continue
        return resultats
    finally:
        executeur.shutdown(wait=False, cancel_futures=True)


def rechercher_catalyseurs_catalysishub(limite: int = 10, exclus: list[str] | None = None) -> list[dict]:
    """Récupère des surfaces catalytiques et leur reactionEnergy pour CO/CO2.

    Utilise l'API GraphQL de Catalysis-Hub (timeout de 8 s). Les adsorptions vérifiées depuis la
    phase gazeuse (A(g) + * -> A*, sans espèce parasite, énergie entre -4.0 et 1.0 eV) sont
    prioritaires, puis l'adsorbat CO avant CO2. Si l'API échoue, dépasse le délai ou ne renvoie
    rien d'exploitable, bascule sur le jeu de secours intégré.

    Args:
        limite: nombre maximal de candidats retournés.
        exclus: formules à exclure (insensible à la casse).

    Returns:
        Liste de dictionnaires : formule, facette, energie_adsorption, adsorbat, source,
        equation, pub_id, type_energie.
    """
    if limite <= 0:
        return []
    exclus_normalises = {e.strip().lower() for e in (exclus or [])}

    try:
        bruts = _interroger_api(limite, marge=5)
    except (requests.RequestException, ValueError, KeyError, TypeError, AttributeError):
        bruts = []

    bruts.sort(key=lambda c: (c["type_energie"] != TYPE_ADSORPTION, c["adsorbat"] != "CO"))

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

    secours = [c.copy() for c in DONNEES_SECOURS if c["formule"].lower() not in exclus_normalises]
    return secours[:limite]


# --------------------------------------------------------------------------- #
# Score de Sabatier et structures ASE
# --------------------------------------------------------------------------- #
def calculer_score_sabatier(
    energie_adsorption: float,
    adsorbat: str = "CO",
    type_energie: str = TYPE_ADSORPTION,
) -> float | None:
    """Score de Sabatier entre 0 et 1 : gaussienne centrée sur l'optimum de -0.67 eV.

    L'optimum de -0.67 eV n'est scientifiquement valide que pour l'adsorption vérifiée du CO
    (adsorbat == "CO" et type_energie == "adsorption_verifiee"). Dans tous les autres cas,
    la fonction retourne None (énergie non confirmée pour le modèle de Sabatier CO) plutôt
    que de calculer un score trompeur.
    """
    if str(adsorbat).strip() != "CO" or type_energie != TYPE_ADSORPTION:
        return None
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
        score = calculer_score_sabatier(c["energie_adsorption"], c["adsorbat"], c["type_energie"])
        score_txt = f"{score:.4f}" if score is not None else "None (énergie non confirmée)"
        print(f"  {c['formule']:<8} ({c['facette']:<6}) E = {c['energie_adsorption']:+.3f} eV  "
              f"[{c['adsorbat']}] {c['type_energie']} | Sabatier = {score_txt}")
        print(f"      source : {c['source']} | équation : {c['equation']} | pub_id : {c['pub_id']}")

    print("\n=== Test 2 : calculer_score_sabatier ===")
    for e in (-0.67, -0.30, -1.30, 0.0):
        print(f"  CO vérifié   E = {e:+.2f} eV -> score = {calculer_score_sabatier(e):.4f}")
    print(f"  CO2 vérifié  E = -0.67 eV -> {calculer_score_sabatier(-0.67, 'CO2', 'adsorption_verifiee')}")
    print(f"  CO réaction générale E = -0.67 eV -> {calculer_score_sabatier(-0.67, 'CO', 'reaction_generale')}")

    print("\n=== Test 3 : _est_adsorption_gazeuse ===")
    cas = [
        ("CO(g) + * -> CO*", '{"COgas": 1.0, "star": 1.0}', '{"COstar": 1.0}', -0.5),
        ("espèce parasite H2O", '{"COgas": 1.0, "H2Ogas": 1.0, "star": 1.0}', '{"COstar": 1.0}', -0.5),
        ("produit parasite", '{"COgas": 1.0, "star": 1.0}', '{"COstar": 1.0, "H2gas": 1.0}', -0.5),
        ("énergie hors plage", '{"COgas": 1.0, "star": 1.0}', '{"COstar": 1.0}', -5.2),
    ]
    for libelle, reactifs, produits, energie in cas:
        resultat = _est_adsorption_gazeuse(reactifs, produits, "COstar", energie)
        print(f"  {libelle:<22} -> {resultat}")

    print("\n=== Test 4 : generer_structure_ase ===")
    for metal in ("Cu", "Zn"):
        info = generer_structure_ase(metal)
        print(f"  {info['symbole']}: {info['nombre_atomes']} atomes, "
              f"a = {info['parametre_maille']} Å, cellule = {info['dimensions_cellule']}")

    print("\n=== Test 5 : obtenir_proprietes_metal ===")
    for formule in ("Cu", "Cu3Au", "Cu2O", "GaCu"):
        p = obtenir_proprietes_metal(formule)
        print(f"  {formule:<6} coût max = {p['cout_usd_kg']} USD/kg ({p['categorie_cout']}), "
              f"abondance = {p['abondance']}, non documentés = {p['metaux_non_documentes']}, "
              f"données complètes = {p['donnees_completes']}")