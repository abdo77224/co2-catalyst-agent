"""État partagé du graphe LangGraph pour l'agent de découverte de catalyseurs CO2RR."""

from typing import TypedDict


class CatalystState(TypedDict):
    """État global transmis entre les nœuds du graphe LangGraph."""

    objectif: str                    # Objectif scientifique formulé par l'utilisateur
    statut_requete: str              # Ex. : "en_attente", "valide", "invalide", "terminee"
    strategie: str                   # Stratégie de recherche décidée par l'agent
    candidats: list[dict]            # Candidats récupérés (formule, facette, énergie, ...)
    candidat_selectionne: dict       # Candidat retenu à l'itération courante
    score_sabatier: float            # Score de Sabatier du candidat sélectionné (0 à 1)
    decision_durabilite: str         # Verdict durabilité : "accepte" / "rejete" + justification
    feedback: str                    # Retour du critique vers le nœud de recherche
    candidats_rejetes: list[str]     # Formules déjà rejetées (à exclure des recherches suivantes)
    iteration: int                   # Compteur d'itérations de la boucle
    historique_logs: list[str]       # Journal chronologique des actions de l'agent
    rapport_final: str               # Rapport de synthèse produit en fin de workflow