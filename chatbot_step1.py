# etape 1

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "microsoft/DialoGPT-medium"

def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.eval()
    return tokenizer, model, device

def main():
    print("Chatbot—etape 1 ")
    print("Modèle:", MODEL)
    print("Commandes: /reset pour réinitialiser, /exit pour quitter.\n")

    tokenizer, model, device = load_model()

    past_user_inputs = []
    generated_responses = []
    chat_history_ids = None

    while True:
        user = input("Vous: ").strip()
        if not user:
            continue
        if user.lower() in {"/exit", "exit", "quit", ":q"}:
            print("Bot: À bientôt !")
            break
        if user.lower() in {"/reset", "reset"}:
            past_user_inputs.clear()
            generated_responses.clear()
            chat_history_ids = None
            print("Bot: conversation réinitialisée.")
            continue

        # Encodage du tour utilisateur
        new_user_ids = tokenizer.encode(user + tokenizer.eos_token, return_tensors="pt").to(device)

        # Concaténation avec l'historique 
        if chat_history_ids is None:
            bot_input_ids = new_user_ids
        else:
            bot_input_ids = torch.cat([chat_history_ids, new_user_ids], dim=-1)

        # Génération
        with torch.no_grad():
            generated_ids = model.generate(
                bot_input_ids,
                max_length=1000,
                pad_token_id=tokenizer.eos_token_id,
            )

        # Mise à jour de l'historique complet (ids)
        chat_history_ids = generated_ids

        # Décodage de la nouvelle réponse uniquement
        bot_reply_ids = generated_ids[:, bot_input_ids.shape[-1]:]
        bot_reply = tokenizer.decode(bot_reply_ids[0], skip_special_tokens=True)

        past_user_inputs.append(user)
        generated_responses.append(bot_reply)

        print(f"Bot: {bot_reply}\n")

if __name__ == "__main__":
    main()
