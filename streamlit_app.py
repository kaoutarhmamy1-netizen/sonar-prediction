import streamlit as st
import requests
import pandas as pd

# ---- STYLE (arrière-plan bleu + texte blanc) ----
page_bg = """
<style>
body {
    background-color: #0A1A4A; /* Bleu foncé */
    color: white;
}

h1, h2, h3, p, label {
    color: #1E90FF !important;  /* Bleu clair */
    font-weight: bold;
}

.stButton>button {
    background-color: #1E90FF !important;
    color: white !important;
    border-radius: 8px;
    padding: 10px 20px;
}

.stFileUploader label {
    color: white !important;
    font-size: 16px;
}
</style>
"""

st.markdown(page_bg, unsafe_allow_html=True)

# ---- TITRE ----
st.title("📡 SONAR vs MINE Prediction (CSV)")

# ---- UPLOAD FILE ----
uploaded_file = st.file_uploader("Téléverser un fichier CSV contenant EXACTEMENT 60 colonnes :", 
                                 type="csv")

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file, header=None)

    if df.shape[1] != 60:
        st.error("❌ Le fichier doit contenir exactement 60 colonnes !")
    else:
        st.success("✔ Fichier chargé correctement !")

        # Envoi à l'API
        try:
            response = requests.post(
                "http://127.0.0.1:8000/predict_csv",
                files={"file": uploaded_file}
            )
            response.raise_for_status()

            predictions = response.json()["predictions"]

            st.subheader("🧠 Résultats de la prédiction :")
            st.write(predictions)

            st.subheader("📊 Visualisation du CSV chargé :")
            st.dataframe(df)

        except requests.exceptions.RequestException as e:
            st.error(f"Erreur lors de l'appel à l'API : {e}")
