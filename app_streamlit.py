# Étape 3 : Chat DialoGPT + Traductions FR→EN (entrée) & EN→FR (sortie) + Sentiment

import streamlit as st
import torch
import torch.nn.functional as F
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    AutoModelForSeq2SeqLM,
    AutoModelForSequenceClassification,
)

# Chargement des modèles

@st.cache_resource(show_spinner=True)
def load_dialogpt():
    tok = AutoTokenizer.from_pretrained("microsoft/DialoGPT-medium")
    mdl = AutoModelForCausalLM.from_pretrained("microsoft/DialoGPT-medium")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok, mdl

@st.cache_resource(show_spinner=True)
def load_translation_fr_en():
    # FR -> EN pour les saisies
    tok = AutoTokenizer.from_pretrained("Helsinki-NLP/opus-mt-fr-en")
    mdl = AutoModelForSeq2SeqLM.from_pretrained("Helsinki-NLP/opus-mt-fr-en")
    return tok, mdl

@st.cache_resource(show_spinner=True)
def load_translation_en_fr():
    # EN -> FR pour la réponse du bot
    tok = AutoTokenizer.from_pretrained("Helsinki-NLP/opus-mt-en-fr")
    mdl = AutoModelForSeq2SeqLM.from_pretrained("Helsinki-NLP/opus-mt-en-fr")
    return tok, mdl

@st.cache_resource(show_spinner=True)
def load_sentiment_multilingual():
    tok = AutoTokenizer.from_pretrained("nlptown/bert-base-multilingual-uncased-sentiment")
    mdl = AutoModelForSequenceClassification.from_pretrained("nlptown/bert-base-multilingual-uncased-sentiment")
    return tok, mdl


chat_tok, chat_mdl = load_dialogpt()
tr_fr_en_tok, tr_fr_en_mdl = load_translation_fr_en()
tr_en_fr_tok, tr_en_fr_mdl = load_translation_en_fr()
sent_tok, sent_mdl = load_sentiment_multilingual()


# Utilitaires : traduction & sentiment


@torch.inference_mode()
def translate(text: str, tok, mdl, max_new_tokens: int = 128) -> str:
    if not text:
        return ""
    inputs = tok(text, return_tensors="pt", truncation=True)
    outputs = mdl.generate(**inputs, max_new_tokens=max_new_tokens)
    return tok.decode(outputs[0], skip_special_tokens=True)

@torch.inference_mode()
def sentiment_label(text: str) -> str:
    if not text:
        return "neutre"
    inputs = sent_tok(text, return_tensors="pt", truncation=True, padding=True)
    logits = sent_mdl(**inputs).logits
    probs = F.softmax(logits, dim=-1)
    stars = int(torch.argmax(probs, dim=-1).item()) + 1  # classes 0..4 => 1..5
    if stars <= 2:
        return "négatif"
    elif stars == 3:
        return "neutre"
    else:
        return "positif"


# Interface Streamlit

st.title("Chatbot")
st.caption("Saisie en FR → Traduction FR→EN → DialoGPT (EN) → Traduction EN→FR + Sentiment")

# État de session
if "chat_history_ids" not in st.session_state:
    st.session_state.chat_history_ids = None
if "turns" not in st.session_state:
    st.session_state.turns = []

# Affichage de l’historique enrichi
st.subheader("Historique")
if st.session_state.turns:
    for i, t in enumerate(st.session_state.turns, 1):
        st.markdown(f"### Tour {i}")
        with st.container(border=True):
            st.markdown("**Vous (FR)**")
            st.write(t["user_fr"])
            st.markdown("**Vous (EN)**")
            st.write(t["user_en"])
            st.markdown(f"**Sentiment (vous)** : `{t['user_sent']}`")
        with st.container(border=True):
            st.markdown("**Bot (EN)**")
            st.write(t["bot_en"])
            st.markdown("**Bot (FR)**")
            st.write(t["bot_fr"])
            st.markdown(f"**Sentiment (bot)** : `{t['bot_sent']}`")
        st.markdown("---")
else:
    st.info("Commencez la discussion ci-dessous (les traductions et sentiments seront affichés pour chaque message).")

# Saisie utilisateur
with st.form("chat_form", clear_on_submit=True):
    user_input_fr = st.text_input("Votre message (FR)", placeholder="Bonjour !")
    submitted = st.form_submit_button("Envoyer")

# --- Génération d’un tour complet ---
if submitted and user_input_fr.strip():
    user_fr = user_input_fr.strip()

    # Étape 1 : traduction FR→EN
    user_en = translate(user_fr, tr_fr_en_tok, tr_fr_en_mdl)

    # Étape 2 : réponse DialoGPT (entrée en anglais)
    new_user_ids = chat_tok.encode(user_en + chat_tok.eos_token, return_tensors="pt")
    if st.session_state.chat_history_ids is None:
        bot_input_ids = new_user_ids
    else:
        bot_input_ids = torch.cat([st.session_state.chat_history_ids, new_user_ids], dim=-1)

    generated_ids = chat_mdl.generate(
        bot_input_ids,
        max_length=1000,
        pad_token_id=chat_tok.eos_token_id,
    )

    st.session_state.chat_history_ids = generated_ids
    bot_reply_ids = generated_ids[:, bot_input_ids.shape[-1]:]
    bot_en = chat_tok.decode(bot_reply_ids[0], skip_special_tokens=True)

    # Étape 3 : traduction EN→FR pour la réponse
    bot_fr = translate(bot_en, tr_en_fr_tok, tr_en_fr_mdl) if bot_en else ""

    # Étape 4 : analyse du sentiment (en EN)
    user_sent = sentiment_label(user_en)
    bot_sent = sentiment_label(bot_en)

    st.session_state.turns.append({
        "user_fr": user_fr,
        "user_en": user_en,
        "user_sent": user_sent,
        "bot_en": bot_en,
        "bot_fr": bot_fr,
        "bot_sent": bot_sent,
    })

    st.rerun()

# Barre d’outils
left, right = st.columns(2)
with left:
    if st.button("Réinitialiser la conversation"):
        st.session_state.chat_history_ids = None
        st.session_state.turns = []
        st.rerun()
with right:
    st.caption(
        "Modèles : microsoft/DialoGPT-medium • Helsinki-NLP/opus-mt-fr-en • Helsinki-NLP/opus-mt-en-fr • nlptown/bert-base-multilingual-uncased-sentiment"
    )
