"""Nœuds de l'agent CO2RR : gardien, planificateur, générateur, simulateur, évaluateur, rapport.

Chaque nœud prend l'état LangGraph (CatalystState) et retourne un dict de mise à jour.
Le LLM (Gemini 2.5 Flash) est appelé avec des sorties structurées Pydantic ; en cas
d'indisponibilité (quota, réseau), chaque nœud dispose d'un repli déterministe.
Les données de coût, d'abondance et de stabilité proviennent du référentiel objectif
de tools_chemistry.py : le LLM ne doit pas en inventer.
"""

import os
import re
from functools import lru_cache
from typing import Literal

from ase.data import atomic_numbers
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field

from state import CatalystState
from tools_chemistry import (
    E_OPTIMUM_EV,
    NON_DOCUMENTE,
    SOURCE_REELLE,
    TYPE_ADSORPTION,
    calculer_score_sabatier,
    generer_structure_ase,
    obtenir_proprietes_metal,
    rechercher_catalyseurs_catalysishub,
)

MODELE_LLM = "gemini-3.5-flash-lite"
SEUIL_ACTIVITE = 0.65
ITERATIONS_MAX = 3
LIMITE_CANDIDATS = 10
BONUS_COUT_FAIBLE = 0.15   # Bonus ajouté au score de Sabatier pour un coût "faible" (données complètes)
TAILLE_TOP = 3

LIBELLES_TYPE_ENERGIE = {
    "adsorption_verifiee": "Adsorption depuis la phase gazeuse (vérifiée)",
    "reaction_generale": "Réaction générale (adsorption gazeuse non vérifiée)",
}

MOTS_CLES_CHIMIE = (
    "cataly", "co2", "co₂", "réduction", "reduction", "électro", "electro", "matériau",
    "materiau", "surface", "adsorption", "éthylène", "ethylene", "méthane", "methane",
    "formiate", "dft", "sabatier", "cuivre", "métal", "metal", "alliage", "carbone",
)


# --------------------------------------------------------------------------- #
# Schémas de sortie structurée (Pydantic)
# --------------------------------------------------------------------------- #
class VerdictGardien(BaseModel):
    pertinent: bool = Field(description="True si la requête concerne la catalyse, la chimie des matériaux ou la réduction du CO2.")
    raison: str = Field(description="Justification courte du verdict.")
    message_utilisateur: str = Field(description="Message poli en français expliquant le hors-sujet ; chaîne vide si la requête est pertinente.")


class PlanStrategie(BaseModel):
    strategie: str = Field(description="Stratégie de recherche de catalyseurs en 2 à 4 phrases, actionnable et précise.")


class ChoixCandidat(BaseModel):
    formule: str = Field(description="Formule du candidat choisi, copiée exactement depuis la liste fournie.")
    facette: str = Field(description="Facette du candidat choisi, copiée exactement depuis la liste fournie.")
    justification: str = Field(description="Justification scientifique du choix, en 1 à 3 phrases.")


class EvaluationCatalyseur(BaseModel):
    durabilite: str = Field(description="Évaluation de la durabilité (abondance, toxicité, recyclabilité, durée de vie), fondée uniquement sur les données fournies.")
    stabilite_electrochimique: str = Field(description="Stabilité en conditions CO2RR, fondée uniquement sur les données fournies.")
    cout: str = Field(description="Évaluation du coût et de la disponibilité du métal, fondée uniquement sur les données fournies.")
    decision: Literal["accepte", "rejete"] = Field(description="Décision globale sur durabilité, stabilité et coût.")
    feedback: str = Field(description="Si rejet : consigne précise pour l'itération suivante ; sinon chaîne vide.")


class RedactionRapport(BaseModel):
    resume: str = Field(
        description=(
            "Résumé exécutif de 3 à 5 phrases. Le travail est une présélection informatique : n'emploie jamais "
            "« catalyseur validé » ni « validation expérimentale » comme si une expérience avait été réalisée."
        )
    )
    justification_durabilite: str = Field(
        description=(
            "Justification de la durabilité du candidat retenu selon les critères de présélection informatique "
            "(ou des limites s'il n'est pas retenu), fondée uniquement sur les données fournies. "
            "Ne présente jamais le candidat comme expérimentalement validé."
        )
    )
    perspectives: str = Field(
        description=(
            "Perspectives et vérifications expérimentales/DFT recommandées, en 2 à 4 phrases, présentées comme "
            "des étapes futures à réaliser et jamais comme déjà effectuées."
        )
    )


# --------------------------------------------------------------------------- #
# Utilitaires
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=1)
def _get_llm() -> ChatGoogleGenerativeAI:
    """Instancie le LLM à la demande (évite une erreur à l'import si la clé est absente)."""
    cle = os.environ.get("GEMINI_API_KEY")
    if not cle:
        raise EnvironmentError("Variable d'environnement GEMINI_API_KEY absente.")
    return ChatGoogleGenerativeAI(model=MODELE_LLM, google_api_key=cle)


def _interroger(schema: type[BaseModel], systeme: str, utilisateur: str) -> BaseModel:
    """Appelle Gemini avec sortie structurée et retourne une instance du schéma."""
    llm_structure = _get_llm().with_structured_output(schema)
    resultat = llm_structure.invoke([SystemMessage(content=systeme), HumanMessage(content=utilisateur)])
    if resultat is None:
        raise ValueError("Sortie structurée vide renvoyée par le LLM.")
    return resultat


def _logs(state: CatalystState, noeud: str, *messages: str, iteration: int | None = None) -> list[str]:
    """Retourne l'historique mis à jour avec une ou plusieurs traces du nœud."""
    n = state.get("iteration", 0) if iteration is None else iteration
    nouvelles = [f"[{noeud.upper()}] (itération {n}) {m}" for m in messages]
    return list(state.get("historique_logs", [])) + nouvelles


def _extraire_symboles(formule: str) -> list[str]:
    """Extrait les symboles chimiques valides (ordre d'apparition, sans doublon) d'une formule."""
    symboles: list[str] = []
    for s in re.findall(r"[A-Z][a-z]?", formule or ""):
        if s in atomic_numbers and s != "X" and s not in symboles:
            symboles.append(s)
    return symboles


def _trouver_candidat(candidats: list[dict], formule: str, facette: str) -> dict | None:
    """Retrouve un candidat par formule (+ facette si possible), insensible à la casse."""
    f = (formule or "").strip().lower()
    face = (facette or "").strip().lower()
    for c in candidats:
        if c["formule"].lower() == f and c["facette"].lower() == face:
            return c
    for c in candidats:
        if c["formule"].lower() == f:
            return c
    return None


def _fmt(valeur, decimales: int = 3) -> str:
    try:
        return f"{float(valeur):.{decimales}f}"
    except (TypeError, ValueError):
        return "n/d"


def _fmt_cout(valeur) -> str:
    """Formate un coût en USD/kg, ou 'non documenté' si la valeur est absente."""
    if isinstance(valeur, (int, float)):
        return f"{valeur:g} USD/kg"
    return NON_DOCUMENTE


def _cellule(valeur) -> str:
    """Nettoie une valeur pour une cellule de tableau Markdown."""
    return str(valeur).replace("|", "/").replace("\n", " ")


def _formater_proprietes(proprietes: dict) -> str:
    """Met en forme les données objectives d'un candidat pour un prompt ou un rapport."""
    lignes = []
    for symbole, p in proprietes.get("metaux", {}).items():
        lignes.append(
            f"- {symbole} : coût = {_fmt_cout(p.get('cout_usd_kg'))} (catégorie : {p.get('categorie_cout', 'inconnu')}) ; "
            f"abondance = {p.get('abondance', 'inconnu')} ; stabilité CO2RR = {p.get('stabilite_co2rr', NON_DOCUMENTE)}"
        )
    if not lignes:
        lignes.append(f"- Aucun métal identifié dans la formule : {NON_DOCUMENTE}.")
    lignes.append(
        f"- Synthèse (cas le plus défavorable) : coût max = {_fmt_cout(proprietes.get('cout_usd_kg'))}, "
        f"catégorie de coût = {proprietes.get('categorie_cout', 'inconnu')}, "
        f"abondance = {proprietes.get('abondance', 'inconnu')}"
    )
    non_documentes = proprietes.get("metaux_non_documentes", [])
    if non_documentes:
        lignes.append(f"- Métaux {NON_DOCUMENTE}s dans le référentiel : {', '.join(non_documentes)}.")
    return "\n".join(lignes)


# --------------------------------------------------------------------------- #
# a) Gardien
# --------------------------------------------------------------------------- #
def noeud_gardien(state: CatalystState) -> dict:
    """Vérifie que l'objectif relève de la catalyse / chimie des matériaux / CO2RR."""
    objectif = (state.get("objectif") or "").strip()
    message = ""

    if not objectif:
        pertinent, raison, origine = False, "Objectif vide.", "règle"
    else:
        try:
            verdict = _interroger(
                VerdictGardien,
                "Tu es le gardien d'un agent de recherche en catalyse. Tu valides uniquement les requêtes "
                "portant sur la catalyse, la chimie des matériaux ou la réduction du CO2. "
                "Si la requête est hors sujet, rédige un message poli en français qui l'explique.",
                f"Requête de l'utilisateur : {objectif}",
            )
            pertinent, raison, message, origine = verdict.pertinent, verdict.raison, verdict.message_utilisateur, "LLM"
        except Exception as erreur:  # repli heuristique si le LLM est indisponible
            pertinent = any(m in objectif.lower() for m in MOTS_CLES_CHIMIE)
            raison = f"Heuristique par mots-clés (LLM indisponible : {type(erreur).__name__})."
            origine = "heuristique"

    if pertinent:
        return {
            "statut_requete": "valide",
            "historique_logs": _logs(state, "gardien", f"Requête validée ({origine}) : {raison}"),
        }

    message = message or (
        "Votre demande ne semble pas concerner la catalyse, la chimie des matériaux ou la réduction du CO2. "
        "Cet agent est spécialisé dans la découverte de catalyseurs pour la réduction électrochimique du CO2 ; "
        "n'hésitez pas à reformuler votre question dans ce cadre."
    )
    return {
        "statut_requete": "invalide",
        "rapport_final": f"## Requête hors périmètre\n\n{message}",
        "historique_logs": _logs(state, "gardien", f"Requête rejetée ({origine}) : {raison}"),
    }


# --------------------------------------------------------------------------- #
# b) Planificateur
# --------------------------------------------------------------------------- #
def noeud_planificateur(state: CatalystState) -> dict:
    """Définit ou ajuste la stratégie de recherche ; incrémente l'itération."""
    iteration = state.get("iteration", 0) + 1
    objectif = state.get("objectif", "")
    feedback = state.get("feedback", "")
    rejetes = state.get("candidats_rejetes", [])

    try:
        plan = _interroger(
            PlanStrategie,
            "Tu es le planificateur d'un agent de découverte de catalyseurs pour la réduction du CO2 (CO2RR). "
            "Tu proposes une stratégie de recherche fondée sur le principe de Sabatier (optimum d'adsorption "
            f"du CO autour de {E_OPTIMUM_EV} eV), en intégrant durabilité, stabilité électrochimique et coût.",
            f"Objectif : {objectif}\n"
            f"Itération : {iteration}/{ITERATIONS_MAX}\n"
            f"Feedback de l'itération précédente : {feedback or 'aucun (première itération)'}\n"
            f"Candidats déjà rejetés : {', '.join(rejetes) if rejetes else 'aucun'}\n"
            "Formule la stratégie à appliquer maintenant.",
        )
        strategie, origine = plan.strategie, "LLM"
    except Exception as erreur:
        strategie = (
            f"Rechercher des surfaces dont l'énergie d'adsorption du CO est proche de {E_OPTIMUM_EV} eV, "
            "en privilégiant des métaux abondants, stables et peu coûteux."
        )
        if feedback:
            strategie += f" Tenir compte du retour précédent : {feedback}"
        origine = f"repli ({type(erreur).__name__})"

    return {
        "iteration": iteration,
        "strategie": strategie,
        "historique_logs": _logs(state, "planificateur", f"Stratégie définie ({origine}) : {strategie}", iteration=iteration),
    }


# --------------------------------------------------------------------------- #
# c) Générateur
# --------------------------------------------------------------------------- #
def _classer_candidats(candidats: list[dict]) -> list[dict]:
    """Enrichit les candidats (score de Sabatier strict CO, coût) et les trie par score composite décroissant.

    Si l'énergie n'est pas une adsorption vérifiée de CO, calculer_score_sabatier retourne None :
    le score préliminaire et le bonus de coût sont mis à 0.0 et sabatier_valide = False.
    """
    enrichis = []
    for c in candidats:
        proprietes = obtenir_proprietes_metal(c["formule"])
        score_brut = calculer_score_sabatier(
            c["energie_adsorption"],
            c.get("adsorbat", "CO"),
            c.get("type_energie", "reaction_generale"),
        )
        sabatier_valide = score_brut is not None
        score = score_brut if sabatier_valide else 0.0
        cout_faible = proprietes["categorie_cout"] == "faible" and proprietes["donnees_completes"]
        bonus = BONUS_COUT_FAIBLE if (sabatier_valide and cout_faible) else 0.0
        enrichis.append(
            {
                **c,
                "sabatier_valide": sabatier_valide,
                "score_sabatier_prelim": score,
                "categorie_cout": proprietes["categorie_cout"],
                "cout_usd_kg": proprietes["cout_usd_kg"],
                "abondance": proprietes["abondance"],
                "bonus_cout": bonus,
                "score_composite": round(score + bonus, 4),
            }
        )
    enrichis.sort(
        key=lambda c: (
            not c["sabatier_valide"],
            -c["score_composite"],
            -c["score_sabatier_prelim"],
            c.get("type_energie") != TYPE_ADSORPTION,
        )
    )
    return enrichis


def noeud_generateur(state: CatalystState) -> dict:
    """Récupère des candidats via Catalysis-Hub, les classe (Sabatier + coût) et sélectionne le meilleur."""
    bruts = rechercher_catalyseurs_catalysishub(
        limite=LIMITE_CANDIDATS, exclus=state.get("candidats_rejetes", [])
    )
    if not bruts:
        return {
            "candidats": [],
            "candidat_selectionne": {},
            "historique_logs": _logs(state, "generateur", "Aucun candidat disponible (tous exclus ou source vide)."),
        }

    candidats = _classer_candidats(bruts)
    sources = ", ".join(sorted({c.get("source", "inconnue") for c in candidats}))

    lignes_top = []
    for rang, c in enumerate(candidats[:TAILLE_TOP], start=1):
        statut_sab = (
            f"Sabatier = {c['score_sabatier_prelim']:.3f} | bonus coût = +{c['bonus_cout']:.2f} | "
            f"composite = {c['score_composite']:.3f}"
            if c["sabatier_valide"]
            else "[énergie non confirmée pour Sabatier CO]"
        )
        lignes_top.append(
            f"Top {rang} : {c['formule']} ({c['facette']}) | E_ads = {c['energie_adsorption']:+.3f} eV | "
            f"{statut_sab} | coût = {c['categorie_cout']} ({_fmt_cout(c['cout_usd_kg'])}) | "
            f"{c.get('type_energie', 'n/d')}"
        )

    lignes_llm = []
    for rang, c in enumerate(candidats, start=1):
        info_sab = (
            f"score_sabatier={c['score_sabatier_prelim']:.3f} | bonus_cout={c['bonus_cout']:.2f} | "
            f"score_composite={c['score_composite']:.3f} | sabatier_valide=True"
            if c["sabatier_valide"]
            else "score_sabatier=N/A [énergie non confirmée pour Sabatier CO] | sabatier_valide=False"
        )
        lignes_llm.append(
            f"{rang}. formule={c['formule']} | facette={c['facette']} | E_ads={c['energie_adsorption']:+.3f} eV | "
            f"{info_sab} | cout={_fmt_cout(c['cout_usd_kg'])} ({c['categorie_cout']}) | "
            f"abondance={c['abondance']} | adsorbat={c.get('adsorbat', 'n/d')} | "
            f"type_energie={c.get('type_energie', 'n/d')} | source={c.get('source', 'n/d')}"
        )
    liste = "\n".join(lignes_llm)

    choisi: dict | None = None
    justification = ""
    origine = "LLM"
    try:
        choix = _interroger(
            ChoixCandidat,
            "Tu es un expert en catalyse hétérogène. Tu sélectionnes, parmi une liste classée par score composite "
            "décroissant (score de Sabatier + bonus de coût faible), le meilleur candidat catalytique pour la CO2RR "
            "selon la stratégie donnée. Privilégie impérativement les candidats dont l'énergie d'adsorption CO est "
            "vérifiée (sabatier_valide=True). Tu peux t'écarter du premier rang uniquement si la stratégie ou le "
            "feedback le justifie. Tu dois recopier exactement la formule et la facette d'un élément de la liste, et "
            "ne jamais inventer de donnée de coût.",
            f"Objectif : {state.get('objectif', '')}\n"
            f"Stratégie courante : {state.get('strategie', '')}\n"
            f"Feedback précédent : {state.get('feedback', '') or 'aucun'}\n\n"
            f"Candidats classés :\n{liste}",
        )
        choisi = _trouver_candidat(candidats, choix.formule, choix.facette)
        justification = choix.justification
    except Exception:
        choisi = None

    if choisi is None:  # repli : meilleur score composite (premier de la liste ordonnée)
        choisi = candidats[0]
        justification = "Sélection de repli : candidat au meilleur score composite (Sabatier + coût)."
        origine = "repli"

    selection = {**choisi, "justification_selection": justification}
    return {
        "candidats": candidats,
        "candidat_selectionne": selection,
        "historique_logs": _logs(
            state, "generateur",
            f"{len(candidats)} candidats récupérés et classés (source : {sources}).",
            *lignes_top,
            f"Candidat sélectionné ({origine}) : {choisi['formule']} ({choisi['facette']}), "
            f"E_ads = {choisi['energie_adsorption']:+.3f} eV. {justification}",
        ),
    }


# --------------------------------------------------------------------------- #
# d) Simulateur
# --------------------------------------------------------------------------- #
def noeud_simulateur(state: CatalystState) -> dict:
    """Calcule le score de Sabatier (si adsorption CO vérifiée) et génère la structure ASE."""
    candidat = state.get("candidat_selectionne") or {}
    if "energie_adsorption" not in candidat:
        return {
            "score_sabatier": 0.0,
            "historique_logs": _logs(state, "simulateur", "Aucun candidat à simuler : score fixé à 0.0."),
        }

    score_brut = calculer_score_sabatier(
        candidat["energie_adsorption"],
        candidat.get("adsorbat", "CO"),
        candidat.get("type_energie", "reaction_generale"),
    )
    sabatier_valide = score_brut is not None
    score = score_brut if sabatier_valide else 0.0

    structure: dict = {}
    symbole_utilise = ""
    for symbole in _extraire_symboles(candidat["formule"]):
        try:
            structure = generer_structure_ase(symbole)
            symbole_utilise = symbole
            break
        except (ValueError, KeyError, TypeError):
            continue

    enrichi = {
        **candidat,
        "score_sabatier": score,
        "sabatier_valide": sabatier_valide,
        "structure_ase": structure,
    }
    if structure:
        detail = (
            f"structure ASE générée pour {symbole_utilise} : {structure['nombre_atomes']} atomes, "
            f"a = {structure['parametre_maille']} Å."
        )
    else:
        detail = "aucun symbole chimique exploitable pour générer une structure ASE."

    if sabatier_valide:
        log_score = (
            f"Score de Sabatier de {candidat['formule']} : {score:.4f} "
            f"(E_ads = {candidat['energie_adsorption']:+.3f} eV)."
        )
    else:
        log_score = (
            f"Calcul de Sabatier (-0.67 eV) bloqué pour {candidat['formule']} : l'énergie "
            f"({candidat['energie_adsorption']:+.3f} eV, adsorbat={candidat.get('adsorbat', 'n/d')}, "
            f"type={candidat.get('type_energie', 'n/d')}) n'est pas une adsorption vérifiée de CO "
            "depuis la phase gazeuse (score fixé à 0.0)."
        )

    return {
        "score_sabatier": score,
        "candidat_selectionne": enrichi,
        "historique_logs": _logs(
            state, "simulateur",
            log_score,
            detail.capitalize(),
        ),
    }


# --------------------------------------------------------------------------- #
# e) Évaluateur
# --------------------------------------------------------------------------- #
def _evaluation_de_repli(proprietes: dict) -> EvaluationCatalyseur:
    """Évaluation déterministe minimale (LLM indisponible), basée sur le référentiel objectif."""
    categorie = proprietes["categorie_cout"]
    acceptable = categorie == "faible" and proprietes["donnees_completes"]
    return EvaluationCatalyseur(
        durabilite=f"Évaluation simplifiée (LLM indisponible) : abondance = {proprietes['abondance']}.",
        stabilite_electrochimique=proprietes["stabilite_co2rr"],
        cout=f"Catégorie de coût : {categorie} ({_fmt_cout(proprietes['cout_usd_kg'])}).",
        decision="accepte" if acceptable else "rejete",
        feedback=""
        if acceptable
        else "Privilégier des métaux de coût faible, abondants et documentés dans le référentiel.",
    )


def noeud_evaluateur(state: CatalystState) -> dict:
    """Évalue durabilité, stabilité, coût et activité (score >= 0.65) du candidat."""
    candidat = state.get("candidat_selectionne") or {}
    score = float(state.get("score_sabatier", 0.0))

    if "formule" not in candidat:
        feedback = "Aucun candidat exploitable : élargir la recherche (autres métaux, alliages ou facettes)."
        return {
            "decision_durabilite": "rejete",
            "feedback": feedback,
            "historique_logs": _logs(state, "evaluateur", f"Rejet : aucun candidat. Feedback : {feedback}"),
        }

    formule = candidat["formule"]
    proprietes = obtenir_proprietes_metal(formule)

    # Blocage scientifique immédiat si l'énergie d'adsorption CO n'est pas confirmée
    if not candidat.get("sabatier_valide", False):
        feedback = "Énergie d'adsorption CO non confirmée : impossible d'appliquer le critère de Sabatier CO (-0.67 eV)."
        rejetes = list(state.get("candidats_rejetes", []))
        if formule not in rejetes:
            rejetes.append(formule)
        return {
            "decision_durabilite": "rejete",
            "feedback": feedback,
            "candidats_rejetes": rejetes,
            "candidat_selectionne": {
                **candidat,
                "proprietes_objectives": proprietes,
                "evaluation": {
                    "durabilite": NON_DOCUMENTE,
                    "stabilite_electrochimique": proprietes["stabilite_co2rr"],
                    "cout": f"{proprietes['categorie_cout']} ({_fmt_cout(proprietes['cout_usd_kg'])})",
                    "activite_ok": False,
                    "decision_llm": "rejete",
                },
            },
            "historique_logs": _logs(
                state, "evaluateur",
                f"Candidat {formule} REJETÉ automatiquement. Feedback : {feedback}",
            ),
        }

    energie = float(candidat["energie_adsorption"])
    activite_ok = score >= SEUIL_ACTIVITE

    try:
        evaluation = _interroger(
            EvaluationCatalyseur,
            "Tu es un expert en électrocatalyse durable. Tu évalues un catalyseur pour la CO2RR sur "
            "la durabilité, la stabilité électrochimique et le coût. "
            "Appuie-toi EXCLUSIVEMENT sur ces données physico-chimiques fournies. "
            "Si une donnée est 'non documenté', mentionne-le explicitement sans inventer de chiffre. "
            "Le critère d'activité est déjà tranché par un calcul : ne le remets pas en cause.",
            f"Objectif : {state.get('objectif', '')}\n"
            f"Catalyseur : {formule}, facette {candidat.get('facette', 'n/d')}\n"
            f"Énergie d'adsorption : {energie:+.3f} eV | Score de Sabatier : {score:.3f}\n"
            f"Critère d'activité (score >= {SEUIL_ACTIVITE}) : {'satisfait' if activite_ok else 'NON satisfait'}\n\n"
            f"Données physico-chimiques objectives (référentiel) :\n{_formater_proprietes(proprietes)}\n\n"
            "Décide 'accepte' seulement si durabilité, stabilité et coût sont globalement acceptables.",
        )
        origine = "LLM"
    except Exception as erreur:
        evaluation = _evaluation_de_repli(proprietes)
        origine = f"repli ({type(erreur).__name__})"

    accepte = activite_ok and evaluation.decision == "accepte"
    decision = "accepte" if accepte else "rejete"

    mise_a_jour: dict = {
        "decision_durabilite": decision,
        "candidat_selectionne": {
            **candidat,
            "proprietes_objectives": proprietes,
            "evaluation": {
                "durabilite": evaluation.durabilite,
                "stabilite_electrochimique": evaluation.stabilite_electrochimique,
                "cout": evaluation.cout,
                "activite_ok": activite_ok,
                "decision_llm": evaluation.decision,
            },
        },
    }

    if accepte:
        mise_a_jour["feedback"] = ""
        resume = f"Candidat {formule} ACCEPTÉ ({origine}), score {score:.3f}."
    else:
        motifs: list[str] = []
        if not activite_ok:
            if energie > E_OPTIMUM_EV:
                sens = "liaison trop faible : viser des surfaces liant le CO plus fortement (E_ads plus négative)"
            else:
                sens = "liaison trop forte : viser des surfaces liant le CO plus faiblement (E_ads moins négative)"
            motifs.append(
                f"activité insuffisante (score {score:.2f} < {SEUIL_ACTIVITE}, E_ads = {energie:+.2f} eV vs "
                f"optimum {E_OPTIMUM_EV} eV ; {sens})"
            )
        if evaluation.decision == "rejete":
            motifs.append(evaluation.feedback or "durabilité, stabilité ou coût jugés insuffisants")
        feedback = f"{formule} rejeté : " + " ; ".join(motifs) + "."
        rejetes = list(state.get("candidats_rejetes", []))
        if formule not in rejetes:
            rejetes.append(formule)
        mise_a_jour["feedback"] = feedback
        mise_a_jour["candidats_rejetes"] = rejetes
        resume = f"Candidat {formule} REJETÉ ({origine}). Feedback : {feedback}"

    mise_a_jour["historique_logs"] = _logs(
        state, "evaluateur",
        f"Données objectives : coût = {proprietes['categorie_cout']} ({_fmt_cout(proprietes['cout_usd_kg'])}), "
        f"abondance = {proprietes['abondance']}.",
        f"Coût : {evaluation.cout}",
        f"Stabilité : {evaluation.stabilite_electrochimique}",
        resume,
    )
    return mise_a_jour


# --------------------------------------------------------------------------- #
# f) Rapport
# --------------------------------------------------------------------------- #
def noeud_rapport(state: CatalystState) -> dict:
    """Génère le rapport scientifique final en Markdown."""
    candidat = state.get("candidat_selectionne") or {}
    accepte = state.get("decision_durabilite") == "accepte"
    score = state.get("score_sabatier", 0.0)
    sabatier_valide = candidat.get("sabatier_valide", False)
    iteration = state.get("iteration", 0)
    evaluation = candidat.get("evaluation", {})
    structure = candidat.get("structure_ase", {})
    rejetes = state.get("candidats_rejetes", [])
    formule = candidat.get("formule", "aucun")

    proprietes = candidat.get("proprietes_objectives") or (obtenir_proprietes_metal(formule) if candidat else {})
    source = candidat.get("source", "n/d")
    source_reelle = source == SOURCE_REELLE
    type_energie = candidat.get("type_energie", "n/d")
    equation = candidat.get("equation", NON_DOCUMENTE)
    pub_id = candidat.get("pub_id", NON_DOCUMENTE)
    donnees_objectives = _formater_proprietes(proprietes) if proprietes else "Aucune donnée objective disponible."
    score_texte = (
        _fmt(score, 4)
        if sabatier_valide
        else "Non calculé (énergie d'adsorption CO non confirmée)"
    )

    try:
        redaction = _interroger(
            RedactionRapport,
            "Tu es un chercheur en électrocatalyse et tu rédiges la synthèse d'un rapport scientifique en français. "
            "N'invente aucune valeur numérique : appuie-toi uniquement sur les données fournies. "
            "Si une donnée est 'non documenté', mentionne-le sans inventer. "
            "Précise la provenance des données (calcul DFT réel ou jeu de secours). "
            "Il s'agit d'une présélection informatique : n'écris jamais qu'un catalyseur est « validé » ni qu'une "
            "validation expérimentale a été réalisée ; parle de « candidat retenu selon les critères de "
            "présélection informatique ».",
            f"Objectif : {state.get('objectif', '')}\n"
            f"Verdict : {'candidat retenu selon les critères de présélection informatique' if accepte else 'aucun candidat retenu selon les critères de présélection après ' + str(iteration) + ' itération(s)'}\n"
            f"Candidat : {formule} (facette {candidat.get('facette', 'n/d')})\n"
            f"E_ads : {_fmt(candidat.get('energie_adsorption'))} eV | Score de Sabatier : {score_texte}\n"
            f"Source des données : {source} | Type d'énergie : {type_energie}\n"
            f"Équation : {equation} | pub_id : {pub_id}\n"
            f"Données physico-chimiques objectives :\n{donnees_objectives}\n"
            f"Évaluation durabilité : {evaluation.get('durabilite', 'n/d')}\n"
            f"Évaluation stabilité : {evaluation.get('stabilite_electrochimique', 'n/d')}\n"
            f"Évaluation coût : {evaluation.get('cout', 'n/d')}\n"
            f"Candidats rejetés : {', '.join(rejetes) if rejetes else 'aucun'}",
        )
        resume, justification, perspectives = redaction.resume, redaction.justification_durabilite, redaction.perspectives
    except Exception:
        resume = (
            f"Le candidat {formule} a été {'retenu selon les critères de présélection informatique' if accepte else 'identifié comme meilleur candidat sans satisfaire tous les critères de présélection'} "
            f"après {iteration} itération(s)."
        )
        justification = evaluation.get("durabilite", "Justification non disponible (LLM indisponible).")
        perspectives = "Confirmer par des calculs DFT complets et des tests électrochimiques expérimentaux."

    titre_candidat = "Candidat retenu – présélection informatique" if accepte else "Meilleur candidat identifié (non retenu)"
    lignes = [
        "# Rapport de découverte de catalyseur : CO2RR",
        "",
        f"**Objectif :** {state.get('objectif', '')}  ",
        f"**Itérations effectuées :** {iteration}  ",
        f"**Verdict :** {'Candidat retenu – présélection informatique' if accepte else 'Aucun candidat retenu selon les critères de présélection'}",
        "",
        "## 1. Résumé",
        resume,
        "",
        f"## 2. {titre_candidat}",
    ]

    if candidat:
        provenance = (
            f"{source} (données DFT réelles issues de l'API)"
            if source_reelle
            else f"{source} (jeu de secours intégré, non issu de l'API)"
        )
        lignes += [
            "| Propriété | Valeur |",
            "|---|---|",
            f"| Formule | {_cellule(formule)} |",
            f"| Facette | {_cellule(candidat.get('facette', 'n/d'))} |",
            f"| Adsorbat | {_cellule(candidat.get('adsorbat', 'n/d'))} |",
            f"| Énergie d'adsorption | {_fmt(candidat.get('energie_adsorption'))} eV |",
            f"| Type d'énergie | {_cellule(LIBELLES_TYPE_ENERGIE.get(type_energie, type_energie))} |",
            f"| Source des données | {_cellule(provenance)} |",
            f"| Équation / Référence (pub_id) | {_cellule(equation)} (pub_id : {_cellule(pub_id)}) |",
            f"| Coût du métal (cas le plus défavorable) | {_fmt_cout(proprietes.get('cout_usd_kg'))} |",
            f"| Catégorie de coût | {_cellule(proprietes.get('categorie_cout', 'inconnu'))} |",
            f"| Abondance | {_cellule(proprietes.get('abondance', 'inconnu'))} |",
            f"| Stabilité électrochimique (référentiel objectif) | {_cellule(proprietes.get('stabilite_co2rr', NON_DOCUMENTE))} |",
        ]
        if not source_reelle:
            lignes += [
                "",
                "> ⚠️ Les valeurs proviennent du jeu de secours intégré (valeurs représentatives de la littérature), "
                "et non d'un calcul DFT récupéré via Catalysis-Hub.",
            ]
        if not sabatier_valide:
            lignes += [
                "",
                "> 🚫 **Calcul de Sabatier bloqué :** L'énergie disponible ne correspond pas à une adsorption "
                "vérifiée de CO depuis la phase gazeuse (`CO(g) + * -> CO*`). Le critère de Sabatier (-0.67 eV) "
                "n'a donc pas été appliqué.",
            ]
    else:
        lignes.append("Aucun candidat exploitable n'a pu être obtenu.")

    lignes += [
        "",
        "## 3. Performance catalytique (principe de Sabatier)",
        f"- Score de Sabatier : **{score_texte}** (seuil d'activité : {SEUIL_ACTIVITE})",
        f"- Optimum de référence : {E_OPTIMUM_EV} eV (valide uniquement pour CO adsorbé)",
        f"- Critère d'activité : {'satisfait' if evaluation.get('activite_ok') else 'non satisfait'}",
        "",
        "## 4. Structure cristalline (ASE)",
    ]
    if structure:
        lignes += [
            f"- Métal modélisé : {structure.get('symbole', 'n/d')} (slab fcc(111), 2×2×3, vide de 10 Å)",
            f"- Nombre d'atomes : {structure.get('nombre_atomes', 'n/d')}",
            f"- Paramètre de maille (équivalent fcc) : {structure.get('parametre_maille', 'n/d')} Å",
            f"- Dimensions de la cellule : {structure.get('dimensions_cellule', 'n/d')} Å",
        ]
    else:
        lignes.append("Structure ASE non disponible pour ce candidat.")

    lignes += [
        "",
        "## 5. Justification de la durabilité",
        justification,
        "",
        f"- **Durabilité :** {evaluation.get('durabilite', 'n/d')}",
        f"- **Stabilité électrochimique :** {evaluation.get('stabilite_electrochimique', 'n/d')}",
        f"- **Coût :** {evaluation.get('cout', 'n/d')}",
        "",
        "### Données objectives par métal (référentiel)",
        donnees_objectives,
        "",
        "## 6. Candidats écartés",
        ", ".join(rejetes) if rejetes else "Aucun.",
        "",
        "## 7. Perspectives",
        perspectives,
    ]

    return {
        "rapport_final": "\n".join(lignes),
        "statut_requete": "terminee",
        "historique_logs": _logs(state, "rapport", "Rapport final généré."),
    }