"""Interface Streamlit de l'agent de découverte de catalyseurs CO2RR (Étape B).

Lancement : streamlit run app.py
Ce fichier ne dépend que de l'API publique de graph.py, agents.py et tools_chemistry.py
(aucun de ces fichiers n'est modifié).
"""

import os
import re
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="CO2RR Catalyst Discovery Agent", page_icon="🧪", layout="wide")

try:
    from agents import ITERATIONS_MAX, SEUIL_ACTIVITE
    from graph import app_graph, etat_initial
    from tools_chemistry import (
        E_OPTIMUM_EV,
        SOURCE_FALLBACK,
        SOURCE_REELLE,
        TYPE_ADSORPTION,
        calculer_score_sabatier,
    )
except Exception as erreur_import:  # dépendance manquante, fichier absent, etc.
    st.error(f"Impossible de charger le pipeline : {type(erreur_import).__name__} : {erreur_import}")
    st.info("Vérifiez que graph.py, agents.py, state.py et tools_chemistry.py sont dans le même dossier "
            "et que `pip install -r requirements.txt` a été exécuté.")
    st.stop()

# Nom du modèle réellement utilisé par les agents (import séparé : une absence de
# cette constante ne doit pas empêcher l'application de démarrer).
try:
    from agents import MODELE_LLM
except Exception:
    MODELE_LLM = None

# --------------------------------------------------------------------------- #
# Constantes et style
# --------------------------------------------------------------------------- #
PRESETS = {
    "🧪 Standard": "Trouver un catalyseur performant, stable et peu coûteux pour la réduction électrochimique du CO2 en CO",
    "💶 Contrainte coût strict": "Identifier un catalyseur abondant à moins de 50 USD/kg pour la réduction électrochimique du CO2",
    "🚫 Test Gardien (hors-sujet)": "Donne-moi la recette du couscous marocain",
}

ETAPES = [
    ("gardien", "🛡️", "Gardien"),
    ("planificateur", "🧭", "Planificateur"),
    ("generateur", "⚗️", "Générateur"),
    ("simulateur", "🖥️", "Simulateur"),
    ("evaluateur", "⚖️", "Évaluateur"),
    ("rapport", "📝", "Rapporteur"),
]

COULEUR_TEXTE = "#7d8590"  # gris neutre lisible en thème clair comme sombre

AVERTISSEMENT_SABATIER = (
    "**Avertissement scientifique.** Le score de Sabatier calculé à partir de l'énergie d'adsorption du CO est un "
    "indicateur de pré-sélection (screening) : il ne prouve ni l'activité catalytique expérimentale ni la sélectivité "
    "vers le CO. Cette dernière dépend aussi du potentiel appliqué, de l'électrolyte, de la compétition avec la "
    "réaction de dégagement d'hydrogène (HER), de la stabilité et de la morphologie réelle du matériau. Toute "
    "conclusion doit être confirmée par des calculs plus complets et par l'expérience."
)

st.markdown(
    """
<style>
.block-container {padding-top: 2.2rem; max-width: 1250px;}
.hero-title {font-size: 2.1rem; font-weight: 800; margin-bottom: .1rem;
  background: linear-gradient(90deg,#2e7da8,#2ea08a); -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;}
.hero-sub {opacity: .8; margin-bottom: .8rem;}
.pipeline {display:flex; flex-wrap:wrap; gap:.45rem; align-items:center; margin:.4rem 0 1.2rem;}
.step {background: rgba(46,125,168,.12); border:1px solid rgba(46,125,168,.5); border-radius:999px;
  padding:.28rem .85rem; font-size:.9rem; font-weight:600;}
.arrow {opacity:.5; font-weight:700;}
.badge {display:inline-block; padding:.4rem 1rem; border-radius:10px; font-weight:700; font-size:1.05rem;}
.badge-ok {background:rgba(46,160,67,.15); color:#2ea043; border:1px solid #2ea043;}
.badge-warn {background:rgba(210,153,34,.15); color:#d29922; border:1px solid #d29922;}
.badge-ko {background:rgba(218,54,51,.15); color:#f0524f; border:1px solid #f0524f;}
.badge-src {display:inline-block; padding:.3rem .8rem; border-radius:8px; font-weight:600; font-size:.95rem;
  border:1px solid rgba(125,133,144,.5); background:rgba(125,133,144,.12);}
</style>
""",
    unsafe_allow_html=True,
)


# --------------------------------------------------------------------------- #
# Utilitaires
# --------------------------------------------------------------------------- #
def trouver_cle_gemini() -> tuple[str | None, str]:
    """Cherche GEMINI_API_KEY : environnement, st.secrets, puis secrets Colab."""
    cle = os.environ.get("GEMINI_API_KEY")
    if cle:
        return cle, "variable d'environnement"
    try:
        cle = st.secrets.get("GEMINI_API_KEY")
        if cle:
            return str(cle), "st.secrets"
    except Exception:
        pass
    try:
        from google.colab import userdata  # type: ignore

        cle = userdata.get("GEMINI_API_KEY")
        if cle:
            return str(cle), "secrets Colab"
    except Exception:
        pass
    return None, ""


def md(texte) -> str:
    """Échappe les caractères Markdown d'un texte brut (logs, valeurs)."""
    return re.sub(r"([\\`*_{}\[\]#|$~<>])", r"\\\1", str(texte))


def num(valeur) -> float | None:
    try:
        return float(valeur)
    except (TypeError, ValueError):
        return None


def fmt_cout(valeur) -> str:
    v = num(valeur)
    return f"{v:g} USD/kg" if v is not None else "non documenté"


def libelle_etape(noeud: str) -> str:
    for cle, icone, nom in ETAPES:
        if cle in noeud.lower():
            return f"{icone} {nom}"
    return f"▫️ {noeud}"


def nouveaux_logs(precedents: list[str], logs: list[str]) -> list[str]:
    """Isole les logs ajoutés par un nœud (l'état renvoie l'historique complet)."""
    if not logs:
        return []
    if logs[: len(precedents)] == precedents:
        return logs[len(precedents):]
    return logs


# --------------------------------------------------------------------------- #
# Barre latérale
# --------------------------------------------------------------------------- #
st.session_state.setdefault("objectif", PRESETS["🧪 Standard"])


def choisir_preset(texte: str) -> None:
    st.session_state["objectif"] = texte


# Chargement automatique de la clé Gemini (environnement, st.secrets ou secrets Colab), avant
# toute exécution du pipeline : aucune saisie ni affichage dans l'interface. Sans clé, les nœuds
# utilisent leurs replis déterministes (sans LLM).
cle, _origine = trouver_cle_gemini()
if cle:
    os.environ["GEMINI_API_KEY"] = cle

with st.sidebar:
    st.header("🧪 CO2RR Agent")

    st.subheader("🎯 Exemples d'objectifs")
    for libelle, texte in PRESETS.items():
        st.button(libelle, on_click=choisir_preset, args=(texte,), use_container_width=True)

    st.subheader("⚙️ Paramètres scientifiques")
    with st.container(border=True):
        st.markdown(
            f"**Modèle :** {md(MODELE_LLM) if MODELE_LLM else 'non défini (agents.MODELE_LLM)'}  \n"
            f"**Optimum Sabatier CO :** {E_OPTIMUM_EV} eV  \n"
            f"**Seuil d'activité :** {SEUIL_ACTIVITE}  \n"
            f"**Max itérations :** {ITERATIONS_MAX}"
        )

# --------------------------------------------------------------------------- #
# En-tête
# --------------------------------------------------------------------------- #
st.markdown('<div class="hero-title">CO2RR Catalyst Discovery Agent</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="hero-sub">Découverte agentique de catalyseurs pour la réduction électrochimique du CO₂, '
    "guidée par le principe de Sabatier, les données DFT de Catalysis-Hub et un référentiel objectif "
    "de coût, d'abondance et de stabilité.</div>",
    unsafe_allow_html=True,
)
chaine = '<span class="arrow">→</span>'.join(
    f'<span class="step">{icone} {nom}</span>' for _, icone, nom in ETAPES
)
st.markdown(f'<div class="pipeline">{chaine}</div>', unsafe_allow_html=True)
st.caption(
    "Architecture multi-agents LangGraph : le Gardien filtre la requête, le Planificateur définit la stratégie, "
    "le Générateur classe les candidats, le Simulateur calcule le score de Sabatier et la structure ASE, "
    "l'Évaluateur juge durabilité, stabilité et coût (avec boucle de rétroaction), le Rapporteur rédige la synthèse."
)

objectif = st.text_area("Objectif de recherche", key="objectif", height=100)
lancer = st.button("🚀 Lancer la découverte", type="primary")

# --------------------------------------------------------------------------- #
# Exécution (streaming LangGraph)
# --------------------------------------------------------------------------- #
if lancer:
    if not objectif.strip():
        st.warning("Veuillez saisir un objectif de recherche.")
    else:
        st.session_state.pop("resultat", None)
        etat = dict(etat_initial(objectif.strip()))
        historique: list[str] = list(etat.get("historique_logs", []))
        debut = time.time()
        erreur = None

        statut = st.status("Exécution du pipeline multi-agents...", expanded=True)
        try:
            for chunk in app_graph.stream(etat_initial(objectif.strip()), stream_mode="updates"):
                for noeud, maj in chunk.items():
                    maj = maj or {}
                    logs = maj.get("historique_logs") or []
                    nouveaux = nouveaux_logs(historique, logs)
                    historique = logs if logs[: len(historique)] == historique else historique + logs
                    etat.update(maj)
                    etat["historique_logs"] = historique

                    with statut:
                        iteration = maj.get("iteration", etat.get("iteration", 0))
                        st.markdown(f"**{libelle_etape(noeud)}**" + (f"  ·  itération {iteration}" if iteration else ""))
                        if nouveaux:
                            st.markdown("\n".join(f"- {md(ligne)}" for ligne in nouveaux))
        except Exception as e:
            erreur = e

        duree = time.time() - debut
        if erreur is not None:
            statut.update(label=f"Erreur pendant l'exécution : {type(erreur).__name__}", state="error", expanded=True)
            st.error(f"{type(erreur).__name__} : {erreur}")
        else:
            statut.update(label=f"Pipeline terminé en {duree:.1f} s", state="complete", expanded=False)
            st.session_state["resultat"] = {"etat": etat, "duree": duree}


# --------------------------------------------------------------------------- #
# Tableau de bord des résultats
# --------------------------------------------------------------------------- #
def score_modele(energie: float) -> float | None:
    """Score de Sabatier du modèle du projet, pour une adsorption CO vérifiée."""
    try:
        v = calculer_score_sabatier(float(energie), "CO", TYPE_ADSORPTION)
        return None if v is None else float(v)
    except Exception:
        return None


def figure_volcan(candidats: list[dict], selection: dict):
    energies = [e for e in (num(c.get("energie_adsorption")) for c in candidats) if e is not None]
    bas = min([-2.0] + [e - 0.2 for e in energies])
    haut = max([0.5] + [e + 0.2 for e in energies])
    xs = np.linspace(bas, haut, 400)
    ys = [score_modele(x) for x in xs]
    legende_courbe = "Modèle de Sabatier (score vs E_ads)"
    if any(y is None for y in ys):
        ys = np.exp(-(((xs - E_OPTIMUM_EV) / 0.4) ** 2) / 2)
        legende_courbe = "Courbe de Sabatier (gaussienne illustrative)"

    with plt.rc_context({"text.color": COULEUR_TEXTE, "axes.labelcolor": COULEUR_TEXTE,
                         "xtick.color": COULEUR_TEXTE, "ytick.color": COULEUR_TEXTE,
                         "axes.edgecolor": COULEUR_TEXTE}):
        fig, ax = plt.subplots(figsize=(9, 4.8))
        fig.patch.set_alpha(0)
        ax.patch.set_alpha(0)
        ax.plot(xs, ys, color="#2e7da8", lw=2.5, label=legende_courbe)
        ax.fill_between(xs, ys, alpha=0.12, color="#2e7da8")
        ax.axvline(E_OPTIMUM_EV, color="#2ea08a", ls="--", lw=1.4, label=f"Optimum {E_OPTIMUM_EV} eV")
        ax.axhline(SEUIL_ACTIVITE, color="#d29922", ls=":", lw=1.6, label=f"Seuil d'activité {SEUIL_ACTIVITE}")

        valides = [c for c in candidats if c.get("sabatier_valide") and num(c.get("energie_adsorption")) is not None]
        non_valides = [c for c in candidats if not c.get("sabatier_valide") and num(c.get("energie_adsorption")) is not None]
        if valides:
            ax.scatter([c["energie_adsorption"] for c in valides],
                       [num(c.get("score_sabatier_prelim")) or 0.0 for c in valides],
                       s=70, color="#2ea043", edgecolor="white", zorder=5, label="Candidats (CO vérifié)")
        if non_valides:
            ax.scatter([c["energie_adsorption"] for c in non_valides], [0.0] * len(non_valides),
                       s=60, marker="x", color="#f0524f", zorder=5, label="Énergie non confirmée (score 0.0)")
        e_sel = num(selection.get("energie_adsorption")) if selection else None
        if e_sel is not None:
            y_sel = num(selection.get("score_sabatier")) or 0.0
            ax.scatter([e_sel], [y_sel], s=260, facecolors="none", edgecolors="#d29922", linewidths=2.2,
                       zorder=6, label="Candidat retenu")

        for i, c in enumerate(candidats):
            e = num(c.get("energie_adsorption"))
            if e is None:
                continue
            y = (num(c.get("score_sabatier_prelim")) or 0.0) if c.get("sabatier_valide") else 0.0
            ax.annotate(c.get("formule", "?"), (e, y), textcoords="offset points",
                        xytext=(6, 8 + 9 * (i % 3)), fontsize=8, color=COULEUR_TEXTE)

        ax.set_xlabel("Énergie d'adsorption (eV)")
        ax.set_ylabel("Score de Sabatier")
        ax.set_ylim(-0.05, 1.1)
        ax.set_title("Volcano plot de Sabatier (adsorption du CO)", color=COULEUR_TEXTE)
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8, loc="upper left", framealpha=0.3)
        fig.tight_layout()
    return fig


def extraire_positions(structure: dict):
    """Positions atomiques : lues dans la structure si présentes, sinon reconstruites avec ASE."""
    n_attendu = structure.get("nombre_atomes")
    for cle in ("positions", "coordonnees", "coordinates", "positions_atomiques"):
        try:
            arr = np.array(structure.get(cle), dtype=float)
        except (TypeError, ValueError):
            continue
        if arr.ndim == 2 and arr.shape[1] == 3 and (n_attendu in (None, len(arr))):
            symboles = structure.get("symboles") or [structure.get("symbole", "?")] * len(arr)
            return arr, list(symboles), "lues dans la structure générée"
    try:
        from ase.build import fcc111

        atomes = fcc111(structure["symbole"], size=(2, 2, 3), a=float(structure["parametre_maille"]), vacuum=10.0)
        return atomes.get_positions(), atomes.get_chemical_symbols(), "reconstruites avec ASE (fcc(111), 2×2×3, vide 10 Å)"
    except Exception:
        return None, None, ""


def figure_structure(positions: np.ndarray, couches: np.ndarray):
    palette = ["#2e7da8", "#2ea08a", "#d29922", "#a371f7"]
    with plt.rc_context({"text.color": COULEUR_TEXTE, "axes.labelcolor": COULEUR_TEXTE,
                         "xtick.color": COULEUR_TEXTE, "ytick.color": COULEUR_TEXTE,
                         "axes.edgecolor": COULEUR_TEXTE}):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.4))
        fig.patch.set_alpha(0)
        for ax in (ax1, ax2):
            ax.patch.set_alpha(0)
            ax.grid(alpha=0.2)
        for k in sorted(set(couches)):
            masque = couches == k
            couleur = palette[k % len(palette)]
            ax1.scatter(positions[masque, 0], positions[masque, 1], s=420 - 90 * k, color=couleur,
                        edgecolor="white", alpha=0.85, label=f"Couche {k + 1}")
            ax2.scatter(positions[masque, 0], positions[masque, 2], s=260, color=couleur,
                        edgecolor="white", alpha=0.85)
        ax1.set_title("Vue de dessus (x–y)", color=COULEUR_TEXTE)
        ax1.set_xlabel("x (Å)")
        ax1.set_ylabel("y (Å)")
        ax1.set_aspect("equal", adjustable="datalim")
        ax1.legend(fontsize=8, framealpha=0.3)
        ax2.set_title("Vue de profil (x–z)", color=COULEUR_TEXTE)
        ax2.set_xlabel("x (Å)")
        ax2.set_ylabel("z (Å)")
        fig.tight_layout()
    return fig


def carte(titre: str, texte: str) -> None:
    with st.container(border=True):
        st.markdown(f"**{titre}**")
        st.write(texte or "n/d")


def afficher_resultats(etat: dict, duree: float) -> None:
    candidat = etat.get("candidat_selectionne") or {}
    candidats = etat.get("candidats") or []
    evaluation = candidat.get("evaluation") or {}
    proprietes = candidat.get("proprietes_objectives") or {}
    invalide = etat.get("statut_requete") == "invalide"
    accepte = etat.get("decision_durabilite") == "accepte"

    st.divider()
    st.subheader("📊 Résultats")
    onglets = st.tabs(["🏁 Synthèse & Métriques", "📈 Candidats & Courbe de Sabatier",
                       "🔬 Structure cristalline (ASE)", "📄 Rapport scientifique"])

    # --- Onglet 1 ---------------------------------------------------------- #
    with onglets[0]:
        if invalide:
            st.markdown('<span class="badge badge-ko">🚫 Requête hors périmètre</span>', unsafe_allow_html=True)
            st.info(etat.get("rapport_final", "Requête rejetée par le Gardien."))
        else:
            if accepte:
                st.markdown('<span class="badge badge-ok">✅ Candidat retenu – présélection informatique</span>', unsafe_allow_html=True)
            else:
                st.markdown('<span class="badge badge-warn">⚠️ Candidat non retenu – présélection informatique</span>', unsafe_allow_html=True)
            st.caption(f"{etat.get('iteration', 0)} itération(s) sur {ITERATIONS_MAX} max · {duree:.1f} s")
            st.caption("Décision prise selon les critères du modèle (données Catalysis-Hub, score de Sabatier, "
                       "coût, stabilité) : il s'agit d'une présélection informatique, sans validation expérimentale.")

            if candidat:
                valide = bool(candidat.get("sabatier_valide"))
                score = num(candidat.get("score_sabatier", etat.get("score_sabatier")))
                cout = candidat.get("cout_usd_kg", proprietes.get("cout_usd_kg"))
                categorie = candidat.get("categorie_cout", proprietes.get("categorie_cout", "inconnu"))

                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Catalyseur retenu", f"{candidat.get('formule', 'n/d')} ({candidat.get('facette', 'n/d')})")
                e = num(candidat.get("energie_adsorption"))
                c2.metric("Énergie d'adsorption", f"{e:+.3f} eV" if e is not None else "n/d")
                c3.metric("Score de Sabatier", f"{score:.3f} / 1.0" if (valide and score is not None) else "n/c")
                c4.metric("Coût métal", fmt_cout(cout))
                c3.caption("Adsorption CO vérifiée" if valide else "Non calculable : adsorption CO non vérifiée")
                c4.caption(f"Catégorie : {categorie}")

                source = candidat.get("source", "n/d")
                if source == SOURCE_REELLE:
                    badge = "🟢 Source : Catalysis-Hub DFT Réel"
                elif source == SOURCE_FALLBACK:
                    badge = "🟡 Source : Fallback Littérature RPBE"
                else:
                    badge = f"⚪ Source : {md(source)}"
                st.markdown(f'<span class="badge-src">{badge}</span>', unsafe_allow_html=True)
                st.markdown(f"**Équation :** `{candidat.get('equation', 'non documenté')}`  ·  "
                            f"**pub_id :** `{candidat.get('pub_id', 'non documenté')}`")
                if candidat.get("type_energie") and candidat.get("type_energie") != TYPE_ADSORPTION:
                    st.warning("L'énergie correspond à une réaction générale et non à une adsorption simple depuis la "
                               "phase gazeuse : le critère de Sabatier CO ne s'applique pas.")

                st.markdown("#### Évaluation du candidat")
                if evaluation.get("durabilite") or evaluation.get("cout"):
                    k1, k2, k3 = st.columns(3)
                    with k1:
                        carte("🌱 Durabilité", evaluation.get("durabilite", "n/d"))
                    with k2:
                        carte("⚡ Stabilité électrochimique", evaluation.get("stabilite_electrochimique", "n/d"))
                    with k3:
                        carte("💶 Coût", evaluation.get("cout", "n/d"))
                else:
                    st.info("Évaluation détaillée non réalisée (candidat rejeté automatiquement avant l'évaluation).")
                if not accepte and etat.get("feedback"):
                    st.warning(f"**Feedback de l'évaluateur :** {etat['feedback']}")
                if candidat.get("justification_selection"):
                    st.caption(f"Justification de la sélection : {candidat['justification_selection']}")
                st.info(AVERTISSEMENT_SABATIER)
            else:
                st.warning("Aucun candidat exploitable n'a été obtenu.")

        if etat.get("strategie"):
            with st.expander("🧭 Stratégie du planificateur"):
                st.write(etat["strategie"])
        with st.expander("🧾 Journal d'exécution complet"):
            st.markdown("\n".join(f"- {md(l)}" for l in etat.get("historique_logs", [])) or "Aucun log.")

    # --- Onglet 2 ---------------------------------------------------------- #
    with onglets[1]:
        if not candidats:
            st.info("Aucun candidat évalué pour cette requête.")
        else:
            colonnes = ["formule", "facette", "energie_adsorption", "score_sabatier_prelim", "categorie_cout",
                        "score_composite", "type_energie", "source", "sabatier_valide"]
            df = pd.DataFrame(candidats)
            df = df[[c for c in colonnes if c in df.columns]]
            st.markdown("#### Classement des candidats")
            st.dataframe(df, use_container_width=True, hide_index=True)
            st.markdown("#### Volcano plot de Sabatier")
            fig = figure_volcan(candidats, candidat)
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)
            st.caption("Les croix rouges sont des candidats dont l'énergie n'est pas une adsorption CO vérifiée : "
                       "le score de Sabatier est bloqué à 0.0 et ils sont rejetés par l'évaluateur.")
            st.info(AVERTISSEMENT_SABATIER)

    # --- Onglet 3 ---------------------------------------------------------- #
    with onglets[2]:
        structure = candidat.get("structure_ase") or {}
        if not structure:
            st.info("Structure ASE non disponible pour ce candidat.")
        else:
            symbole_modele = structure.get("symbole", "n/d")
            st.warning(
                f"**Approximation monométallique, pas une structure d'alliage validée.** La structure ci-dessous "
                f"modélise uniquement un slab du métal constitutif **{md(symbole_modele)}**, utilisé comme "
                f"représentation simplifiée du candidat **{md(candidat.get('formule', 'n/d'))}**. Elle ne représente "
                "ni la composition, ni l'ordre atomique, ni la structure cristallographique réelle d'un alliage ou "
                "d'un composé, et aucune donnée cristallographique validée n'a été utilisée pour la construire. "
                "Elle sert uniquement d'illustration géométrique : les énergies et scores affichés ailleurs ne "
                "proviennent pas de cette structure."
            )
            m1, m2, m3 = st.columns(3)
            m1.metric("Nombre d'atomes", structure.get("nombre_atomes", "n/d"))
            m2.metric("Paramètre de maille a", f"{structure.get('parametre_maille', 'n/d')} Å")
            m3.metric("Métal modélisé", symbole_modele)
            positions, symboles, origine_pos = extraire_positions(structure)
            if origine_pos.startswith("reconstruites"):
                description_slab = "slab fcc(111), 2×2×3, vide de 10 Å (reconstruit avec ASE)"
            else:
                description_slab = "positions lues dans la structure générée par le pipeline"
            st.write(f"**Dimensions de la cellule :** {structure.get('dimensions_cellule', 'n/d')} Å  ·  "
                     f"{description_slab}")
            if positions is None:
                st.warning("Positions atomiques indisponibles.")
            else:
                z_arrondi = np.round(positions[:, 2], 2)
                niveaux = sorted(set(z_arrondi))
                couches = np.array([niveaux.index(z) for z in z_arrondi])
                fig = figure_structure(positions, couches)
                st.pyplot(fig, use_container_width=True)
                plt.close(fig)
                st.caption(f"Positions {origine_pos}. Approximation monométallique de {symbole_modele}.")
                st.dataframe(
                    pd.DataFrame({"élément": symboles, "x (Å)": positions[:, 0].round(3),
                                  "y (Å)": positions[:, 1].round(3), "z (Å)": positions[:, 2].round(3),
                                  "couche": couches + 1}),
                    use_container_width=True, hide_index=True,
                )

    # --- Onglet 4 ---------------------------------------------------------- #
    with onglets[3]:
        rapport = etat.get("rapport_final", "")
        if rapport:
            st.markdown(rapport)
            st.info(AVERTISSEMENT_SABATIER)
            st.download_button("⬇️ Télécharger le rapport (.md)", data=rapport.encode("utf-8"),
                               file_name="rapport_co2rr.md", mime="text/markdown")
        else:
            st.info("Aucun rapport généré.")


resultat = st.session_state.get("resultat")
if resultat:
    afficher_resultats(resultat["etat"], resultat["duree"])