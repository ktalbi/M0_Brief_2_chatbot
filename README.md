# M1_Brief_2_chatbot

# Développer une Application Web de Chat Multimodèle (Traduction et Analyse de Sentiment)

## Description du projet

Ce projet consiste à **développer une application web de conversation intelligente** intégrant plusieurs modèles de traitement du langage naturel (NLP).  
L’objectif est de permettre à un utilisateur francophone de dialoguer avec un modèle de langage anglophone (**DialoGPT**), tout en assurant une **traduction automatique** dans les deux sens (FR→EN et EN→FR), ainsi qu’une **analyse de sentiment** de chaque message échangé.

L’application repose sur **Streamlit** pour l’interface utilisateur et sur les modèles de la bibliothèque **Transformers** de Hugging Face pour la génération, la traduction et la classification de sentiments.  

---

## Technologies utilisées


- **Streamlit** : interface web interactive  
- **Transformers (Hugging Face)** : chargement et utilisation des modèles pré-entraînés  
- **PyTorch** : backend de calcul tensoriel  
- **DialoGPT (Microsoft)** : modèle conversationnel anglophone  
- **Helsinki-NLP/opus-mt-fr-en** : traduction du français vers l’anglais  
- **Helsinki-NLP/opus-mt-en-fr** : traduction de l’anglais vers le français  
- **nlptown/bert-base-multilingual-uncased-sentiment** : analyse de sentiment multilingue  

---

## Objectif du projet

Créer une **application web de chat entièrement en français**, tout en tirant parti d’un modèle de génération de texte anglophone.  
Les objectifs principaux sont :
1. Permettre à l’utilisateur d’échanger naturellement en **français**.  
2. Traduire chaque message **FR→EN** avant envoi à DialoGPT.  
3. Traduire la réponse **EN→FR** pour l’affichage utilisateur.  
4. Fournir une **analyse de sentiment** pour le message utilisateur et la réponse du bot.  

L’application combine ainsi plusieurs tâches NLP : génération, traduction et classification, au sein d’une interface simple.

---

## Architecture de l’application

L’architecture est modulaire et comprend quatre composants principaux :

1. **Chargement des modèles (cache Streamlit)**  
   - `microsoft/DialoGPT-medium` pour la génération de réponses.  
   - `Helsinki-NLP/opus-mt-fr-en` pour la traduction FR→EN.  
   - `Helsinki-NLP/opus-mt-en-fr` pour la traduction EN→FR.  
   - `nlptown/bert-base-multilingual-uncased-sentiment` pour l’analyse de sentiment.

2. **Fonctions utilitaires**  
   - `translate()` : exécute la traduction d’un texte selon le modèle et la direction choisie.  
   - `sentiment_label()` : calcule un score de sentiment (positif, neutre ou négatif) à partir du texte.  

3. **Boucle de génération**  
   - Traduction du message de l’utilisateur en anglais.  
   - Génération de la réponse DialoGPT (en anglais).  
   - Retraduction de la réponse en français.  
   - Calcul et affichage du sentiment des deux côtés.  

4. **Interface utilisateur Streamlit**  
   - Affichage de l’historique des échanges (texte original, traduction et sentiment).  
   - Formulaire d’entrée textuelle.  
   - Boutons de contrôle (réinitialisation, rafraîchissement).  

---

## Fonctionnement détaillé

### 1. Interaction utilisateur
L’utilisateur saisit un message en **français** via le champ de texte Streamlit.

### 2. Traduction FR→EN
Le message est traduit en anglais à l’aide du modèle **Helsinki-NLP/opus-mt-fr-en**, garantissant une entrée compréhensible pour DialoGPT.

### 3. Génération de réponse (EN)
Le modèle **DialoGPT-medium** produit une réponse en anglais en tenant compte du contexte de la conversation (via `chat_history_ids`).

### 4. Traduction EN→FR
La réponse anglaise est traduite en français avec le modèle **Helsinki-NLP/opus-mt-en-fr**, afin d’être présentée dans la langue de l’utilisateur.

### 5. Analyse de sentiment
Chaque texte (utilisateur et bot) est analysé en français grâce au modèle multilingue **BERT** de `nlptown`.  
Les classes possibles sont :
- **négatif** (1 à 2 étoiles)  
- **neutre** (3 étoiles)  
- **positif** (4 à 5 étoiles)  

### 6. Affichage dynamique
L’interface Streamlit affiche :
- le message original et sa traduction ;  
- la réponse du bot (EN et FR) ;  
- les sentiments correspondants.  

L’utilisateur peut consulter l’historique complet de la conversation.

---

## Architecture logicielle

```
chatbot_multimodel
│
├── app_streamlit.py         # Script principal (interface Streamlit)
├── requirements.txt         # Dépendances du projet
└── README.md                # Documentation du projet
```

Chaque interaction est gérée dans une session Streamlit (`st.session_state`) afin de conserver le contexte conversationnel et les traductions associées à chaque tour.

---

## Avantages du cache Streamlit

Les décorateurs `@st.cache_resource` sont utilisés pour :
- éviter le rechargement des modèles à chaque exécution,  
- améliorer les performances et la réactivité,  


---

## Séquence de traitement

1. **Entrée utilisateur (FR)**  
2. `translate(fr→en)` → message anglais  
3. `DialoGPT.generate()` → réponse anglaise  
4. `translate(en→fr)` → réponse française  
5. `sentiment_label()` → polarités utilisateur et bot  
6. Mise à jour de `st.session_state` et affichage  

---



## Installation et exécution

1. Créer un environnement virtuel :
   ```bash
   python -m venv .venv
   source .venv/bin/activate       # sous Windows : .venv\Scripts\activate
   ```

2. Installer les dépendances :

   ```bash
   pip install -r requirements.txt
   ```

3. Lancer l’application :
   ```bash
   streamlit run app_streamlit.py
   ```

4. Ouvrir le navigateur à l’adresse :  
   http://localhost:8501

---

## Résultat attendu

L’application affiche une interface interactive :
- **Zone de saisie** : message en français  
- **Traductions automatiques** : FR→EN et EN→FR  
- **Analyse de sentiment** : positif, neutre, négatif  
- **Historique de conversation complet** avec les traductions et sentiments  
- **Bouton de réinitialisation** pour relancer la discussion  

---

## Fichier `requirements.txt`

```
streamlit
torch
transformers
```

---
