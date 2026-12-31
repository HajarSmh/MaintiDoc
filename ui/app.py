"""Interface de démonstration Streamlit. Lancer : streamlit run ui/app.py"""
import os

import requests
import streamlit as st
import yaml

API = os.getenv("API_URL", "http://localhost:8000")
USERS = yaml.safe_load(open(os.getenv("USERS_FILE", "data/users.yaml"), encoding="utf-8"))["users"]
MODE_SIMPLE, MODE_AGENT = "Question documentaire", "Assistant : historique et ticket"
BOX = {"answered": st.success, "needs_clarification": st.info, "abstained": st.warning,
       "awaiting_approval": st.info, "ticket_created": st.success, "cancelled": st.warning,
       "error": st.error, "budget_exceeded": st.warning, "denied": st.error}
LABEL = {"answered": "Réponse sourcée", "needs_clarification": "Clarification nécessaire", "abstained": "Abstention",
         "awaiting_approval": "Brouillon de ticket : votre approbation est nécessaire", "ticket_created": "Ticket créé",
         "cancelled": "Annulé", "error": "Erreur", "budget_exceeded": "Budget de traitement dépassé", "denied": "Accès refusé"}

st.set_page_config(page_title="MaintiDoc", layout="wide")
st.title("MaintiDoc - assistant documentaire de maintenance")
st.caption("Aide documentaire uniquement : ne remplace ni les procédures de sécurité ni un technicien habilité.")

with st.sidebar:
    user = st.selectbox("Utilisateur (fictif)", USERS, format_func=lambda u: f"{u['id']} ({', '.join(u['groups'])})")
    family = st.selectbox("Famille d'équipement", ["(toutes)", "pompe", "compresseur"])
    mode = st.radio("Mode", [MODE_SIMPLE, MODE_AGENT])

if st.session_state.get("view_user") != user["id"]:      # un brouillon appartient à son auteur : on repart de zéro
    st.session_state["view"], st.session_state["view_user"] = None, user["id"]

headers = {"Authorization": f"Bearer {user['token']}"}
question = st.text_area("Votre question", placeholder="Quel est le seuil du voyant orange sur la pompe P-101 ?")
photo = st.file_uploader("Photo du panneau ou de l'équipement (optionnel)", type=["png", "jpg", "jpeg"])
if photo:
    st.image(photo.getvalue(), width=250)
    st.caption("Mode Assistant : la photo est décrite par le modèle vision-langage (plaque, voyants allumés). "
               "Dans les deux modes, elle sert aussi à retrouver des figures similaires. Elle n'est pas conservée.")


def call(method, path, **kwargs):
    try:
        resp = requests.request(method, f"{API}{path}", headers=headers, timeout=900, **kwargs)
    except requests.RequestException as exc:
        st.error(f"API injoignable : {exc}")
        return None
    if resp.status_code != 200:
        try:
            detail = resp.json().get("detail", resp.text)
        except ValueError:
            detail = resp.text
        st.error(f"Erreur {resp.status_code} : {detail}")
        return None
    return resp.json()


def show_image(doc_id, element_id):
    img = requests.get(f"{API}/elements/{doc_id}/{element_id}/image", headers=headers, timeout=30)
    if img.status_code == 200:
        st.image(img.content)


def render_sources(citations):
    if not citations:
        return
    st.subheader("Sources")
    for c in citations:
        with st.expander(f"{c['document_id']} - page {c['page']} - {c['element_id']} ({c['type']})"):
            st.text(c.get("excerpt") or "")
            if c["type"] in ("figure", "page_ocr"):
                show_image(c["document_id"], c["element_id"])


def render_status(data):
    BOX.get(data["status"], st.info)(LABEL.get(data["status"], data["status"]))
    if data.get("answer"):
        st.markdown(data["answer"])
    if data.get("clarification_question"):
        st.markdown(f"**Question :** {data['clarification_question']}")
    for item in data.get("uncertainties", []):
        st.markdown(f"- Incertitude : {item}")


def act(path, payload):
    data = call("POST", path, json=payload)
    if data is not None:
        st.session_state["view"]["data"] = data
        st.rerun()


def render_ticket_card(data):
    proposal = data["proposed_action"]
    key = proposal["content_hash"][:12]
    st.subheader("Brouillon de ticket à relire")
    st.caption(f"Équipement {proposal['equipment_id']} - empreinte du contenu : {key}. "
               "Seul le contenu exact affiché ci-dessous peut être approuvé.")
    title = st.text_input("Titre", value=proposal["title"], key=f"title_{key}")
    description = st.text_area("Description", value=proposal["description"], height=240, key=f"desc_{key}")
    changed = title != proposal["title"] or description != proposal["description"]
    if changed:
        st.warning("Vous avez modifié le texte : enregistrez la modification pour obtenir une nouvelle empreinte, "
                   "puis approuvez le nouveau contenu.")
    c1, c2, c3 = st.columns(3)
    if c1.button("Approuver ce contenu", type="primary", disabled=changed):
        act("/agent/approve", {"run_id": data["run_id"], "content_hash": proposal["content_hash"]})
    if c2.button("Enregistrer la modification", disabled=not changed):
        act("/agent/edit", {"run_id": data["run_id"], "title": title, "description": description})
    if c3.button("Annuler"):
        act("/agent/cancel", {"run_id": data["run_id"]})


VISUAL_ISSUES = {"flou": "photo floue", "sombre": "photo trop sombre", "reflet": "reflet", "cadrage": "cadrage incomplet",
                 "plaque_illisible": "plaque illisible"}


def render_visual(visual):
    """Ce que le modèle a VU, séparé de ce que les documents ÉTABLISSENT."""
    if not visual:
        return
    st.subheader("Observation de la photo (à confirmer)")
    st.markdown(f"- Plaque lue : {visual.get('equipment_id') or 'non lisible'}\n"
                f"- Voyants allumés : {', '.join(visual.get('lit') or []) or 'aucun identifié'}\n"
                f"- Défauts : {', '.join(VISUAL_ISSUES.get(i, i) for i in visual.get('issues') or []) or 'aucun signalé'}")
    st.caption("Observation automatique : elle ne constitue ni une source, ni un diagnostic.")


def render_agent(data):
    render_status(data)
    render_visual(data.get("visual"))
    for note in data.get("notes", []):
        st.caption(f"Note : {note}")
    if data.get("ticket"):
        st.success(f"Ticket n° {data['ticket']['ticket_id']} enregistré pour {data.get('equipment_id')}.")
    if data.get("history"):
        st.subheader(f"Dernières interventions ({data.get('equipment_id')})")
        st.table(data["history"])
    if data.get("open_tickets"):
        st.subheader("Tickets ouverts")
        st.table(data["open_tickets"])
    render_sources(data.get("citations", []))
    if data["status"] == "awaiting_approval" and data.get("proposed_action"):
        render_ticket_card(data)
    with st.expander("Détails techniques"):
        st.json({"run_id": data["run_id"], "budgets": data.get("budgets", {})})


def render_simple(data):
    render_status(data)
    render_sources(data.get("citations", []))
    with st.expander("Détails techniques"):
        st.json(data["meta"])


if st.button("Poser la question", type="primary") and question.strip():
    chosen = None if family == "(toutes)" else family
    with st.spinner("Recherche et génération en cours (le modèle tourne sur CPU, patience)..."):
        if mode == MODE_AGENT and photo:
            form = {"question": question} | ({"equipment_family": chosen} if chosen else {})
            data = call("POST", "/agent/ask/photo", data=form,
                        files={"file": (photo.name, photo.getvalue(), photo.type)})
        elif mode == MODE_AGENT:
            data = call("POST", "/agent/ask", json={"question": question, "equipment_family": chosen})
        else:
            data = call("POST", "/ask", json={"question": question, "equipment_family": chosen})
        photos = None
        if data is not None and photo:
            found = call("POST", "/search/image", files={"file": (photo.name, photo.getvalue(), photo.type)},
                         params={"equipment_family": chosen} if chosen else {})
            photos = found["results"] if found else []
    st.session_state["view"] = {"mode": mode, "data": data, "photos": photos} if data is not None else None

view = st.session_state.get("view")
if view:
    (render_agent if view["mode"] == MODE_AGENT else render_simple)(view["data"])
    if view.get("photos") is not None:
        st.subheader("Figures visuellement proches de votre photo")
        if not view["photos"]:
            st.info("Aucune figure similaire trouvée.")
        for res in view["photos"]:
            with st.expander(f"{res['document_id']} - page {res['page']} - similarité {res['score']}"):
                st.text(res.get("excerpt") or "")
                show_image(res["document_id"], res["element_id"])
