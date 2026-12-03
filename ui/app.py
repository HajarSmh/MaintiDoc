"""Interface de démonstration Streamlit. Lancer : streamlit run ui/app.py"""
import os

import requests
import streamlit as st
import yaml

API = os.getenv("API_URL", "http://localhost:8000")
USERS = yaml.safe_load(open(os.getenv("USERS_FILE", "data/users.yaml"), encoding="utf-8"))["users"]

st.set_page_config(page_title="MaintiDoc", layout="wide")
st.title("MaintiDoc - assistant documentaire de maintenance")
st.caption("Aide documentaire uniquement : ne remplace ni les procédures de sécurité ni un technicien habilité.")

with st.sidebar:
    user = st.selectbox("Utilisateur (fictif)", USERS, format_func=lambda u: f"{u['id']} ({', '.join(u['groups'])})")
    family = st.selectbox("Famille d'équipement", ["(toutes)", "pompe", "compresseur"])

question = st.text_area("Votre question", placeholder="Quel est le seuil du voyant orange sur la pompe P-101 ?")
photo = st.file_uploader("Photo du panneau ou de l'équipement (optionnel)", type=["png", "jpg", "jpeg"])
if photo:
    st.image(photo.getvalue(), width=250)
    st.caption("La photo sert pour l'instant à retrouver des figures similaires (recherche visuelle CLIP). "
               "Son analyse par un modèle vision-langage est prévue à l'étape suivante.")
headers = {"Authorization": f"Bearer {user['token']}"}


def show_image(doc_id, element_id):
    img = requests.get(f"{API}/elements/{doc_id}/{element_id}/image", headers=headers, timeout=30)
    if img.status_code == 200:
        st.image(img.content)

if st.button("Poser la question", type="primary") and question.strip():
    payload = {"question": question, "equipment_family": None if family == "(toutes)" else family}
    with st.spinner("Recherche et génération en cours (le modèle tourne sur CPU, patience)..."):
        try:
            resp = requests.post(f"{API}/ask", json=payload, headers=headers, timeout=900)
        except requests.RequestException as exc:
            st.error(f"API injoignable : {exc}")
            st.stop()
    if resp.status_code != 200:
        st.error(f"Erreur {resp.status_code} : {resp.text}")
        st.stop()
    data = resp.json()

    box = {"answered": st.success, "needs_clarification": st.info, "abstained": st.warning}[data["status"]]
    box({"answered": "Réponse sourcée", "needs_clarification": "Clarification nécessaire",
         "abstained": "Abstention"}[data["status"]])
    st.markdown(data["answer"])
    if data.get("clarification_question"):
        st.markdown(f"**Question :** {data['clarification_question']}")
    for u in data["uncertainties"]:
        st.markdown(f"- Incertitude : {u}")

    if data["citations"]:
        st.subheader("Sources")
        for c in data["citations"]:
            with st.expander(f"{c['document_id']} - page {c['page']} - {c['element_id']} ({c['type']})"):
                st.text(c.get("excerpt") or "")
                if c["type"] in ("figure", "page_ocr"):
                    show_image(c["document_id"], c["element_id"])
    if photo:
        st.subheader("Figures visuellement proches de votre photo")
        r = requests.post(f"{API}/search/image", headers=headers, timeout=120,
                          files={"file": (photo.name, photo.getvalue(), photo.type)},
                          params={"equipment_family": payload["equipment_family"]} if payload["equipment_family"] else {})
        if r.status_code == 200 and r.json()["results"]:
            for res in r.json()["results"]:
                with st.expander(f"{res['document_id']} - page {res['page']} - similarité {res['score']}"):
                    st.text(res.get("excerpt") or "")
                    show_image(res["document_id"], res["element_id"])
        else:
            st.info(r.json().get("detail", "Aucune figure similaire trouvée.") if r.status_code != 200
                    else "Aucune figure similaire trouvée.")
    with st.expander("Détails techniques"):
        st.json(data["meta"])
