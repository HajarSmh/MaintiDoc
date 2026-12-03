# MaintiDoc - assistant documentaire multimodal pour la maintenance

## 1. Le projet

MaintiDoc aide les techniciens de maintenance à répondre à des questions techniques à partir de manuels, de procédures et de
schémas, avec des **références vérifiables** (document, page, élément). Le système est une aide documentaire : il ne pilote aucun
équipement, ne garantit aucun diagnostic et ne remplace ni les procédures de sécurité ni un technicien habilité.

Le projet est construit en quatre étapes successives, sur une seule application :

| Étape | Contenu | Pondération |
|---|---|---|
| **1. RAG documentaire** | Ingestion, index vectoriel, questions-réponses sourcées | 20 % |
| 2. Multimodalité et fine-tuning | Modèle vision-langage, reranker adapté | 30 % |
| 3. Agentique et MCP | Workflow LangGraph, historique et tickets via MCP, validation humaine | 30 % |
| 4. Client et déploiement | Interface finale, Docker, MLOps | 20 % |

### Architecture cible

```
Interface web (question + photo)
        |
API FastAPI : authentification et droits d'accès
        |
Workflow agentique (LangGraph)                              [étape 3]
   |-- RAG multimodal : texte + images dans Qdrant          [étape 1]
   |-- Reranker adapté                                      [étape 2]
   |-- Modèle vision-langage (Qwen2.5-VL)                   [étape 2]
   '-- Client MCP -> historique, tickets (après approbation humaine) [étape 3]
        |
Vérification des références -> réponse sourcée / clarification / abstention
```

Choix techniques : BGE-M3 (texte), CLIP (images), Qdrant (base vectorielle), PyMuPDF et Tesseract (extraction), LangChain,
FastAPI, Streamlit, LLM à poids ouverts exécuté en local avec Ollama (`qwen2.5:3b`, sur CPU).

---

## 2. Partie 1 : RAG documentaire

### 2.1 Objectif et livrables

**Critère de validation** : une question technique produit une réponse fondée sur des passages accessibles à l'utilisateur,
avec des références vérifiables aux documents et aux pages.

| Livrable | Réalisation |
|---|---|
| L1.1 Cadrage et architecture | Parties 1 et 2 de ce document |
| L1.2 Pipeline d'ingestion | `src/maintidoc/ingestion/` : PyMuPDF, OCR pour les pages scannées, découpage, métadonnées |
| L1.3 Index Qdrant | `src/maintidoc/index/` : collection texte (BGE-M3) et collection images (CLIP) |
| L1.4 API et chaîne RAG | `src/maintidoc/api/` et `src/maintidoc/rag/` : FastAPI, LangChain, Ollama |
| L1.5 Interface | `ui/app.py` : Streamlit |
| L1.6 Tests | `tests/` et `eval/` : tests automatisés, évaluation de la recherche, section 2.5 |

### 2.2 Fonctionnement

**Ingestion.** Chaque PDF est lu page par page. Une page sans texte passe à l'OCR. Le contenu est découpé en passages, tableaux et
figures (un tableau n'est jamais coupé). Chaque élément garde son document, sa version, sa page, sa famille d'équipement et ses
groupes d'accès autorisés. Avant d'être vectorisé, un élément reçoit un en-tête (titre du document et de la section) et les
tableaux sont écrits ligne par ligne, pour que le modèle sache de quel équipement il s'agit.

**Recherche sémantique.** Le texte est vectorisé par BGE-M3 et les images par CLIP, dans deux collections Qdrant portant les mêmes
métadonnées. Chaque question interroge le texte et les images, avec le filtre d'accès **dans la requête**, puis fusionne les deux
classements (Reciprocal Rank Fusion). Une photo envoyée par l'utilisateur peut aussi être comparée aux figures indexées.

**Réponse.** Les meilleurs passages sont donnés au LLM, qui répond en JSON avec des identifiants de sources. Le code vérifie
ensuite chaque réponse :

1. le filtre d'accès est revérifié avant toute citation ;
2. abstention, sans appeler le LLM, si le meilleur score est trop bas (seuil provisoire : 0,62) ;
3. une source inconnue est rejetée ;
4. tout nombre de la réponse doit figurer dans les sources citées ;
5. les passages sont traités comme des données, jamais comme des consignes.

### 2.3 Corpus de test

40 PDF synthétiques sur deux familles (18 pompes, 18 compresseurs) plus 4 rapports internes réservés aux responsables, dont
6 pages scannées. Les 36 manuels sont presque identiques (seul le modèle change), ce qui rend la recherche difficile. Le jeu de
test compte 157 questions annotées (documentaires, pages scannées, accès autorisé et refusé, hors corpus, recherche d'image).

### 2.4 Problèmes rencontrés et corrections

| Constat | Cause | Correction |
|---|---|---|
| Le seuil des voyants n'était jamais retrouvé (Recall@5 = 0,65) | Le tableau ne mentionnait pas son équipement | En-tête de contexte et tableaux en lignes : Recall@5 = **1,00** |
| Des figures de compresseurs polluaient une question sur une pompe | CLIP ne distingue pas les modèles d'un même panneau | Une figure n'est retenue que si le texte pointe aussi vers son document |
| Réponse juste mais écartée, faute de source | Le champ `sources` était facultatif et un petit modèle l'omettait | Tous les champs sont obligatoires dans le schéma envoyé au LLM |

### 2.5 Résultats

**Recherche textuelle** (sans LLM) :

| Type de question | n | Recall@5 | MRR@10 |
|---|---|---|---|
| Documentaire | 102 | 1,00 | 1,00 |
| Page scannée (OCR) | 6 | 1,00 | 1,00 |
| Accès autorisé | 4 | 1,00 | 1,00 |

**Aucune fuite d'accès** sur l'ensemble des questions. Les scores du meilleur résultat sont de 0,64 à 0,74 pour les questions avec
réponse et de 0,39 à 0,60 pour les questions hors corpus.

**Recherche d'images (CLIP)** :

| Mode | Recall@1 | Recall@5 | Recall@10 |
|---|---|---|---|
| Question vers image (CLIP seul) | 0,00 | 0,00 | 0,11 |
| Question vers texte (BGE-M3) | 0,00 | 1,00 | 1,00 |
| Photo vers figures (photo simulée) | 0,03 | 0,14 | 0,39 |

CLIP retrouve le bon *type* de panneau mais pas le bon *modèle* : les 36 panneaux ne diffèrent que par le numéro écrit dessus. Sur
ce corpus, le texte (la légende de la figure) reste le meilleur signal.

### 2.6 Démonstrations

**Test 1 : question documentaire.** « Quel est le seuil du voyant orange sur la pompe P-101 ? » (utilisateur `alice`). Réponse
**90 °C**, source `manuel_pompe_p101`, page 2, `table_2_1`, qui est la valeur attendue.

![Test 1 : réponse sourcée](image-4.png)

**Test 2 : recherche de figures similaires.** `bob` envoie une capture du panneau C-211. Le système renvoie des panneaux de
compresseurs proches (C-207, C-217, similarité 0,998), pas le C-211 : cohérent avec les résultats ci-dessus.

![Test 2 : photo envoyée](image-1.png)
![Test 2 : figures proches](image-2.png)

**Test 3 : question sans rapport avec le corpus.** Le système doit s'abstenir plutôt que d'inventer : le garde-fou de score
l'écarte avant même d'appeler le LLM.

![Test 3 : abstention](image-5.png)

### 2.7 Limites et suite

- Le LLM lit les légendes des figures, pas les images elles-mêmes : l'analyse visuelle relève de l'étape 2.
- Le seuil d'abstention (0,62) est calibré sur des questions hors corpus faciles : à revalider avec des cas plus difficiles.
- Une question vague (équipement non nommé) entraîne une abstention, pas une demande de précision.
- Le corpus synthétique donne des scores très élevés : ils prouvent que la chaîne fonctionne, pas qu'elle tiendra sur de vrais
  manuels.
- Le modèle de 3 milliards de paramètres sur CPU répond en plusieurs dizaines de secondes.

---

## 3. Exécution

```powershell
python -m venv .venv ; .\.venv\Scripts\Activate.ps1
pip install -e ".[dev,ui]"
winget install UB-Mannheim.TesseractOCR        # OCR (ajouter le français)
winget install Ollama.Ollama ; ollama pull qwen2.5:3b

python scripts/generate_corpus.py              # corpus synthétique et questions
python -m maintidoc.ingestion.pipeline ingest  # texte + images -> Qdrant
python eval/run_retrieval_eval.py              # évaluation de la recherche texte
python eval/run_image_eval.py                  # évaluation de la recherche d'images

uvicorn maintidoc.api.main:app --port 8000     # terminal 1
streamlit run ui/app.py                        # terminal 2
```

Utilisateurs fictifs : `alice` (groupe techniciens) et `bob` (groupe responsables, seul à lire les `rapport_interne_*`).
Arrêter l'API avant `ingest` : Qdrant en mode local verrouille son dossier.