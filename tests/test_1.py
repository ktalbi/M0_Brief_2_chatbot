import re
import pytest
import torch
import torch.nn.functional as F
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    AutoModelForSeq2SeqLM,
    AutoModelForSequenceClassification,
    set_seed,
)

# --- Config générale ---
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
set_seed(42)  # un peu plus déterministe

CHAT_MODEL = "microsoft/DialoGPT-medium"
FR_EN = "Helsinki-NLP/opus-mt-fr-en"
EN_FR = "Helsinki-NLP/opus-mt-en-fr"
SENT_MODEL = "nlptown/bert-base-multilingual-uncased-sentiment"


def _has_letters(s: str) -> bool:
    return bool(re.search(r"[A-Za-zÀ-ÖØ-öø-ÿ]", s))


@pytest.fixture(scope="session")
def chat_bundle():
    tok = AutoTokenizer.from_pretrained(CHAT_MODEL)
    mdl = AutoModelForCausalLM.from_pretrained(CHAT_MODEL)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    mdl.to(DEVICE).eval()
    return tok, mdl


@pytest.fixture(scope="session")
def fr_en_bundle():
    tok = AutoTokenizer.from_pretrained(FR_EN)
    mdl = AutoModelForSeq2SeqLM.from_pretrained(FR_EN).to(DEVICE).eval()
    return tok, mdl


@pytest.fixture(scope="session")
def en_fr_bundle():
    tok = AutoTokenizer.from_pretrained(EN_FR)
    mdl = AutoModelForSeq2SeqLM.from_pretrained(EN_FR).to(DEVICE).eval()
    return tok, mdl


@pytest.fixture(scope="session")
def sent_bundle():
    tok = AutoTokenizer.from_pretrained(SENT_MODEL)
    mdl = AutoModelForSequenceClassification.from_pretrained(SENT_MODEL).to(DEVICE).eval()
    return tok, mdl


@torch.inference_mode()
def translate(text: str, tok, mdl, max_new_tokens: int = 64) -> str:
    if not text:
        return ""
    inputs = tok(text, return_tensors="pt", truncation=True).to(DEVICE)
    outputs = mdl.generate(**inputs, max_new_tokens=max_new_tokens)
    return tok.decode(outputs[0], skip_special_tokens=True)


@torch.inference_mode()
def sentiment_label(text: str, tok, mdl) -> str:
    if not text:
        return "neutre"
    inputs = tok(text, return_tensors="pt", truncation=True, padding=True).to(DEVICE)
    logits = mdl(**inputs).logits
    stars = int(torch.argmax(F.softmax(logits, dim=-1), dim=-1).item()) + 1
    return "négatif" if stars <= 2 else ("neutre" if stars == 3 else "positif")


#  TESTS 


def test_translation_fr_en_real(fr_en_bundle):
    tok, mdl = fr_en_bundle
    fr = "Bonjour, comment allez-vous aujourd'hui ?"
    en = translate(fr, tok, mdl)
    assert en and _has_letters(en)
    assert en.lower() != fr.lower() 
    assert any(w in en.lower() for w in ("how", "you", "are", "today")), en



def test_translation_en_fr_real(en_fr_bundle):
    tok, mdl = en_fr_bundle
    en = "This product is amazing and very useful."
    fr = translate(en, tok, mdl)
    assert fr and _has_letters(fr)
    assert fr.lower() != en.lower()
    # souvent 'incroyable' ou 'très utile' (tolérant)
    assert any(w in fr.lower() for w in ("incroy", "utile", "très", "vraiment")), fr



def test_sentiment_fr_real(sent_bundle):
    tok, mdl = sent_bundle
    pos = "J'adore ce produit, il est excellent et très pratique."
    neg = "Ce service est horrible, je suis très déçu."
    assert sentiment_label(pos, tok, mdl) == "positif"
    assert sentiment_label(neg, tok, mdl) in {"négatif", "neutre"}



def test_chat_dialo_real(chat_bundle):
    tok, mdl = chat_bundle
    # DialoGPT   -> anglais 
    user = "Hello! How are you?"
    input_ids = tok.encode(user + tok.eos_token, return_tensors="pt").to(DEVICE)
    out = mdl.generate(
        input_ids,
        max_length=1000,
        pad_token_id=tok.eos_token_id,
    )
    reply_ids = out[:, input_ids.shape[-1]:]
    reply = tok.decode(reply_ids[0], skip_special_tokens=True)
    assert reply and _has_letters(reply)
