import torch
import torch.nn.functional as F
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    AutoModelForSeq2SeqLM,
    AutoModelForSequenceClassification,
)

CHAT_MODEL   = "microsoft/DialoGPT-medium"
TR_FR_EN     = "Helsinki-NLP/opus-mt-fr-en"  # entrée FR → EN
TR_EN_FR     = "Helsinki-NLP/opus-mt-en-fr"  # sortie EN → FR
SENT_MODEL   = "nlptown/bert-base-multilingual-uncased-sentiment"

# --- Chargement des modèles ---------------------------------------------------
def load_chat():
    tok = AutoTokenizer.from_pretrained(CHAT_MODEL)
    mdl = AutoModelForCausalLM.from_pretrained(CHAT_MODEL)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    device = "cuda" if torch.cuda.is_available() else "cpu"
    mdl.to(device).eval()
    return tok, mdl, device

def load_translation(model_name):
    tok = AutoTokenizer.from_pretrained(model_name)
    mdl = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    mdl.eval()
    return tok, mdl

def load_sentiment():
    tok = AutoTokenizer.from_pretrained(SENT_MODEL)
    mdl = AutoModelForSequenceClassification.from_pretrained(SENT_MODEL)
    mdl.eval()
    return tok, mdl

# --- Fonctions utilitaires ----------------------------------------------------
@torch.inference_mode()
def translate(text: str, tok, mdl, max_new_tokens: int = 128) -> str:
    if not text:
        return ""
    inputs = tok(text, return_tensors="pt", truncation=True)
    outputs = mdl.generate(**inputs, max_new_tokens=max_new_tokens)
    return tok.decode(outputs[0], skip_special_tokens=True)

@torch.inference_mode()
def sentiment_label(text: str, tok, mdl) -> str:
    if not text:
        return "neutre"
    inputs = tok(text, return_tensors="pt", truncation=True, padding=True)
    logits = mdl(**inputs).logits
    stars = int(torch.argmax(F.softmax(logits, dim=-1), dim=-1).item()) + 1
    return "négatif" if stars <= 2 else ("neutre" if stars == 3 else "positif")

# --- Application principale ---------------------------------------------------
def main():
    print("Chat FR ⇄ EN (DialoGPT + Traduction + Sentiment)")
    print("Modèles : DialoGPT-medium • opus-mt-fr-en • opus-mt-en-fr • nlptown sentiment")
    print("Commandes : /reset pour réinitialiser, /exit pour quitter.\n")

    chat_tok, chat_mdl, device = load_chat()
    tr_fr_en_tok, tr_fr_en_mdl = load_translation(TR_FR_EN)
    tr_en_fr_tok, tr_en_fr_mdl = load_translation(TR_EN_FR)
    sent_tok, sent_mdl = load_sentiment()

    chat_history_ids = None

    while True:
        user_fr = input("Vous (FR): ").strip()
        if not user_fr:
            continue
        if user_fr.lower() in {"/exit", "exit", "quit", ":q"}:
            print("Bot: À bientôt !")
            break
        if user_fr.lower() in {"/reset", "reset"}:
            chat_history_ids = None
            print("Bot: conversation réinitialisée.")
            continue

        # --- Étape 1 : Traduction FR → EN (entrée)
        user_en = translate(user_fr, tr_fr_en_tok, tr_fr_en_mdl)

        # --- Étape 2 : Génération de la réponse (EN)
        new_user_ids = chat_tok.encode(user_en + chat_tok.eos_token, return_tensors="pt").to(device)
        bot_input_ids = new_user_ids if chat_history_ids is None else torch.cat([chat_history_ids, new_user_ids], dim=-1)

        with torch.inference_mode():
            generated_ids = chat_mdl.generate(
                bot_input_ids,
                max_length=1000,
                pad_token_id=chat_tok.eos_token_id,
            )

        chat_history_ids = generated_ids
        bot_reply_ids = generated_ids[:, bot_input_ids.shape[-1]:]
        bot_en = chat_tok.decode(bot_reply_ids[0], skip_special_tokens=True)

        # --- Étape 3 : Traduction EN → FR (réponse)
        bot_fr = translate(bot_en, tr_en_fr_tok, tr_en_fr_mdl)

        # --- Étape 4 : Analyse de sentiment (multilingue)
        user_sent = sentiment_label(user_en, sent_tok, sent_mdl)
        bot_sent  = sentiment_label(bot_en, sent_tok, sent_mdl)

        # --- Affichage ---------------------------------------------------------
        print("\n--- Tour ---")
        print(f"Vous (FR): {user_fr}")
        print(f"→ EN: {user_en}")
        print(f"Sentiment (vous): {user_sent}")
        print(f"Bot (EN): {bot_en}")
        print(f"→ FR: {bot_fr}")
        print(f"Sentiment (bot): {bot_sent}")
        print("-----------\n")

if __name__ == "__main__":
    main()
