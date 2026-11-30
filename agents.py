"""Nœuds de l'agent CO2RR : gardien, planificateur, générateur, simulateur, évaluateur, rapport.

Chaque nœud prend l'état LangGraph (CatalystState) et retourne un dict de mise à jour.
Le LLM (Gemini 2.5 Flash) est appelé avec des sorties structurées Pydantic ; en cas
d'indisponibilité (quota, réseau), chaque nœud dispose d'un repli déterministe.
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
    calculer_score_sabatier,
    generer_structure_ase,
    rechercher_catalyseurs_catalysishub,
)

MODELE_LLM = "gemini-2.5-flash"
SEUIL_ACTIVITE = 0.65
ITERATIONS_MAX = 3
LIMITE_CANDIDATS = 10
METAUX_COUTEUX = {"Pt", "Pd", "Rh", "Ir", "Ru", "Au", "Os", "Re", "Ag"}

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
    durabilite: str = Field(description="Évaluation de la durabilité (abondance, toxicité, recyclabilité, durée de vie).")
    stabilite_electrochimique: str = Field(description="Stabilité en conditions CO2RR (potentiel, pH, dissolution, empoisonnement).")
    cout: str = Field(description="Évaluation du coût et de la disponibilité du métal.")
    decision: Literal["accepte", "rejete"] = Field(description="Décision globale sur durabilité, stabilité et coût.")
    feedback: str = Field(description="Si rejet : consigne précise pour l'itération suivante ; sinon chaîne vide.")


class RedactionRapport(BaseModel):
    resume: str = Field(description="Résumé exécutif de 3 à 5 phrases.")
    justification_durabilite: str = Field(description="Justification scientifique de la durabilité du catalyseur retenu (ou des limites s'il n'est pas validé).")
    perspectives: str = Field(description="Perspectives et vérifications expérimentales/DFT recommandées, en 2 à 4 phrases.")


# --------------------------------------------------------------------------- #
# Utilitaires
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=1)
def _get_llm() -> ChatGoogleGenerativeAI:
    """Instancie le LLM à la demande (évite une erreur à l'import si la clé est absente)."""
    cle = os.environ.get("GEMINI_API_KEY")
    if not cle:
        raise EnvironmentError("Variable d'environnement GEMINI_API_KEY absente.")
    return ChatGoogleGenerativeAI(model=MODELE_LLM, google_api_key=cle, temperature=0)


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
def noeud_generateur(state: CatalystState) -> dict:
    """Récupère des candidats via Catalysis-Hub puis sélectionne le meilleur selon la stratégie."""
    candidats = rechercher_catalyseurs_catalysishub(
        limite=LIMITE_CANDIDATS, exclus=state.get("candidats_rejetes", [])
    )
    if not candidats:
        return {
            "candidats": [],
            "candidat_selectionne": {},
            "historique_logs": _logs(state, "generateur", "Aucun candidat disponible (tous exclus ou source vide)."),
        }

    source = candidats[0].get("source", "inconnue")
    liste = "\n".join(
        f"- formule={c['formule']} | facette={c['facette']} | E_ads={c['energie_adsorption']:+.3f} eV | "
        f"score_sabatier_prelim={calculer_score_sabatier(c['energie_adsorption']):.3f} | adsorbat={c['adsorbat']}"
        for c in candidats
    )

    choisi: dict | None = None
    justification = ""
    origine = "LLM"
    try:
        choix = _interroger(
            ChoixCandidat,
            "Tu es un expert en catalyse hétérogène. Tu sélectionnes, parmi une liste fournie, le meilleur "
            "candidat catalytique pour la CO2RR selon la stratégie donnée. Tu dois recopier exactement "
            "la formule et la facette d'un élément de la liste.",
            f"Objectif : {state.get('objectif', '')}\n"
            f"Stratégie courante : {state.get('strategie', '')}\n"
            f"Feedback précédent : {state.get('feedback', '') or 'aucun'}\n\n"
            f"Candidats :\n{liste}",
        )
        choisi = _trouver_candidat(candidats, choix.formule, choix.facette)
        justification = choix.justification
    except Exception:
        choisi = None

    if choisi is None:  # repli : meilleur score de Sabatier
        choisi = max(candidats, key=lambda c: calculer_score_sabatier(c["energie_adsorption"]))
        justification = "Sélection de repli : candidat au meilleur score de Sabatier préliminaire."
        origine = "repli"

    selection = {**choisi, "justification_selection": justification}
    return {
        "candidats": candidats,
        "candidat_selectionne": selection,
        "historique_logs": _logs(
            state, "generateur",
            f"{len(candidats)} candidats récupérés (source : {source}).",
            f"Candidat sélectionné ({origine}) : {choisi['formule']} ({choisi['facette']}), "
            f"E_ads = {choisi['energie_adsorption']:+.3f} eV. {justification}",
        ),
    }


# --------------------------------------------------------------------------- #
# d) Simulateur
# --------------------------------------------------------------------------- #
def noeud_simulateur(state: CatalystState) -> dict:
    """Calcule le score de Sabatier et génère la structure ASE du candidat sélectionné."""
    candidat = state.get("candidat_selectionne") or {}
    if "energie_adsorption" not in candidat:
        return {
            "score_sabatier": 0.0,
            "historique_logs": _logs(state, "simulateur", "Aucun candidat à simuler : score fixé à 0.0."),
        }

    score = calculer_score_sabatier(candidat["energie_adsorption"])

    structure: dict = {}
    symbole_utilise = ""
    for symbole in _extraire_symboles(candidat["formule"]):
        try:
            structure = generer_structure_ase(symbole)
            symbole_utilise = symbole
            break
        except (ValueError, KeyError, TypeError):
            continue

    enrichi = {**candidat, "score_sabatier": score, "structure_ase": structure}
    if structure:
        detail = (
            f"structure ASE générée pour {symbole_utilise} : {structure['nombre_atomes']} atomes, "
            f"a = {structure['parametre_maille']} Å."
        )
    else:
        detail = "aucun symbole chimique exploitable pour générer une structure ASE."

    return {
        "score_sabatier": score,
        "candidat_selectionne": enrichi,
        "historique_logs": _logs(
            state, "simulateur",
            f"Score de Sabatier de {candidat['formule']} : {score:.4f} (E_ads = {candidat['energie_adsorption']:+.3f} eV).",
            detail.capitalize(),
        ),
    }


# --------------------------------------------------------------------------- #
# e) Évaluateur
# --------------------------------------------------------------------------- #
def _evaluation_de_repli(formule: str) -> EvaluationCatalyseur:
    """Évaluation déterministe minimale si le LLM est indisponible."""
    couteux = bool(METAUX_COUTEUX & set(_extraire_symboles(formule)))
    return EvaluationCatalyseur(
        durabilite="Évaluation simplifiée (LLM indisponible) : basée sur le coût des métaux constitutifs.",
        stabilite_electrochimique="Non évaluée finement (LLM indisponible).",
        cout="Métal noble ou coûteux." if couteux else "Métal relativement abondant et peu coûteux.",
        decision="rejete" if couteux else "accepte",
        feedback="Privilégier des métaux abondants et peu coûteux (éviter les métaux nobles)." if couteux else "",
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
    energie = float(candidat["energie_adsorption"])
    activite_ok = score >= SEUIL_ACTIVITE

    try:
        evaluation = _interroger(
            EvaluationCatalyseur,
            "Tu es un expert en électrocatalyse durable. Tu évalues un catalyseur pour la CO2RR sur "
            "la durabilité, la stabilité électrochimique et le coût. Sois précis et rigoureux. "
            "Le critère d'activité est déjà tranché par un calcul : ne le remets pas en cause.",
            f"Objectif : {state.get('objectif', '')}\n"
            f"Catalyseur : {formule}, facette {candidat.get('facette', 'n/d')}\n"
            f"Énergie d'adsorption : {energie:+.3f} eV | Score de Sabatier : {score:.3f}\n"
            f"Critère d'activité (score >= {SEUIL_ACTIVITE}) : {'satisfait' if activite_ok else 'NON satisfait'}\n"
            "Décide 'accepte' seulement si durabilité, stabilité et coût sont globalement acceptables.",
        )
        origine = "LLM"
    except Exception as erreur:
        evaluation = _evaluation_de_repli(formule)
        origine = f"repli ({type(erreur).__name__})"

    accepte = activite_ok and evaluation.decision == "accepte"
    decision = "accepte" if accepte else "rejete"

    mise_a_jour: dict = {
        "decision_durabilite": decision,
        "candidat_selectionne": {
            **candidat,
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
    iteration = state.get("iteration", 0)
    evaluation = candidat.get("evaluation", {})
    structure = candidat.get("structure_ase", {})
    rejetes = state.get("candidats_rejetes", [])
    formule = candidat.get("formule", "aucun")

    try:
        redaction = _interroger(
            RedactionRapport,
            "Tu es un chercheur en électrocatalyse et tu rédiges la synthèse d'un rapport scientifique en français. "
            "N'invente aucune valeur numérique : appuie-toi uniquement sur les données fournies.",
            f"Objectif : {state.get('objectif', '')}\n"
            f"Verdict : {'catalyseur validé' if accepte else 'aucun catalyseur validé après ' + str(iteration) + ' itération(s)'}\n"
            f"Candidat : {formule} (facette {candidat.get('facette', 'n/d')})\n"
            f"E_ads : {_fmt(candidat.get('energie_adsorption'))} eV | Score de Sabatier : {_fmt(score, 4)}\n"
            f"Durabilité : {evaluation.get('durabilite', 'n/d')}\n"
            f"Stabilité : {evaluation.get('stabilite_electrochimique', 'n/d')}\n"
            f"Coût : {evaluation.get('cout', 'n/d')}\n"
            f"Candidats rejetés : {', '.join(rejetes) if rejetes else 'aucun'}",
        )
        resume, justification, perspectives = redaction.resume, redaction.justification_durabilite, redaction.perspectives
    except Exception:
        resume = (
            f"Le candidat {formule} a été {'validé' if accepte else 'identifié comme meilleur candidat sans validation complète'} "
            f"après {iteration} itération(s), avec un score de Sabatier de {_fmt(score, 4)}."
        )
        justification = evaluation.get("durabilite", "Justification non disponible (LLM indisponible).")
        perspectives = "Confirmer par des calculs DFT complets et des tests électrochimiques expérimentaux."

    titre_candidat = "Catalyseur retenu" if accepte else "Meilleur candidat (non validé)"
    lignes = [
        "# Rapport de découverte de catalyseur : CO2RR",
        "",
        f"**Objectif :** {state.get('objectif', '')}  ",
        f"**Itérations effectuées :** {iteration}  ",
        f"**Verdict :** {'Catalyseur validé' if accepte else 'Aucun catalyseur validé'}",
        "",
        "## 1. Résumé",
        resume,
        "",
        f"## 2. {titre_candidat}",
    ]

    if candidat:
        lignes += [
            "| Propriété | Valeur |",
            "|---|---|",
            f"| Formule | {formule} |",
            f"| Facette | {candidat.get('facette', 'n/d')} |",
            f"| Adsorbat | {candidat.get('adsorbat', 'n/d')} |",
            f"| Énergie d'adsorption | {_fmt(candidat.get('energie_adsorption'))} eV |",
            f"| Source des données | {candidat.get('source', 'n/d')} |",
        ]
    else:
        lignes.append("Aucun candidat exploitable n'a pu être obtenu.")

    lignes += [
        "",
        "## 3. Performance catalytique (principe de Sabatier)",
        f"- Score de Sabatier : **{_fmt(score, 4)}** (seuil d'activité : {SEUIL_ACTIVITE})",
        f"- Optimum de référence : {E_OPTIMUM_EV} eV",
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