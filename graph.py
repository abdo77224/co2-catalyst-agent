"""Assemblage du graphe LangGraph de l'agent CO2RR et test d'exécution complet."""

import os
from langgraph.graph import END, START, StateGraph

from agents import (
    ITERATIONS_MAX,
    noeud_evaluateur,
    noeud_gardien,
    noeud_generateur,
    noeud_planificateur,
    noeud_rapport,
    noeud_simulateur,
)
from state import CatalystState


def router_apres_gardien(state: CatalystState) -> str:
    """Poursuit vers le planificateur si la requête est valide, sinon termine."""
    return "planificateur" if state.get("statut_requete") == "valide" else "fin"


def router_apres_evaluateur(state: CatalystState) -> str:
    """Va au rapport si accepté ou si le budget d'itérations est atteint, sinon reboucle."""
    if state.get("decision_durabilite") == "accepte" or state.get("iteration", 0) >= ITERATIONS_MAX:
        return "rapport"
    return "planificateur"


def construire_graphe():
    """Construit et compile le graphe d'états de l'agent."""
    graphe = StateGraph(CatalystState)

    graphe.add_node("gardien", noeud_gardien)
    graphe.add_node("planificateur", noeud_planificateur)
    graphe.add_node("generateur", noeud_generateur)
    graphe.add_node("simulateur", noeud_simulateur)
    graphe.add_node("evaluateur", noeud_evaluateur)
    graphe.add_node("rapport", noeud_rapport)

    graphe.add_edge(START, "gardien")
    graphe.add_conditional_edges(
        "gardien", router_apres_gardien, {"planificateur": "planificateur", "fin": END}
    )
    graphe.add_edge("planificateur", "generateur")
    graphe.add_edge("generateur", "simulateur")
    graphe.add_edge("simulateur", "evaluateur")
    graphe.add_conditional_edges(
        "evaluateur", router_apres_evaluateur, {"rapport": "rapport", "planificateur": "planificateur"}
    )
    graphe.add_edge("rapport", END)

    return graphe.compile()


app_graph = construire_graphe()


def _charger_cle_api() -> None:
    """Charge GEMINI_API_KEY depuis l'environnement ou, à défaut, les secrets de Google Colab."""
    if os.environ.get("GEMINI_API_KEY"):
        return
    try:
        from google.colab import userdata

        os.environ["GEMINI_API_KEY"] = userdata.get("GEMINI_API_KEY")
    except Exception:
        pass


def etat_initial(objectif: str) -> CatalystState:
    """Construit l'état de départ complet pour un objectif donné."""
    return {
        "objectif": objectif,
        "statut_requete": "en_attente",
        "strategie": "",
        "candidats": [],
        "candidat_selectionne": {},
        "score_sabatier": 0.0,
        "decision_durabilite": "",
        "feedback": "",
        "candidats_rejetes": [],
        "iteration": 0,
        "historique_logs": [],
        "rapport_final": "",
    }


if __name__ == "__main__":
    _charger_cle_api()
    if not os.environ.get("GEMINI_API_KEY"):
        raise SystemExit(
            "GEMINI_API_KEY introuvable : définissez-la via os.environ ou les Secrets de Google Colab."
        )

    objectif_test = "Trouver un catalyseur performant, stable et peu coûteux pour la réduction du CO2 en éthylène"
    etat_final = etat_initial(objectif_test)
    logs_affiches = 0

    print("=" * 80)
    print(f"OBJECTIF : {objectif_test}")
    print("=" * 80)

    for mise_a_jour in app_graph.stream(etat_final, stream_mode="updates"):
        for nom_noeud, delta in mise_a_jour.items():
            etat_final.update(delta)
            print(f"\n>>> Nœud exécuté : {nom_noeud}")
            for ligne in delta.get("historique_logs", [])[logs_affiches:]:
                print(f"    {ligne}")
            logs_affiches = len(delta.get("historique_logs", [])) or logs_affiches

    print("\n" + "=" * 80)
    print("RAPPORT FINAL")
    print("=" * 80)
    print(etat_final["rapport_final"])