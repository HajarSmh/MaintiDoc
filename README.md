# MaintiDoc - assistant documentaire multimodal pour la maintenance

## 1. Le projet

MaintiDoc aide les techniciens de maintenance à répondre à des questions techniques à partir de manuels, de procédures et de
schémas, avec des **références vérifiables** (document, page, élément). Le système est une aide documentaire : il ne pilote aucun
équipement, ne garantit aucun diagnostic et ne remplace ni les procédures de sécurité ni un technicien habilité.

Le projet est construit en quatre étapes successives, sur une seule application :

| Étape | Contenu | Pondération | État |
|---|---|---|---|
| **1. RAG documentaire** | Ingestion, index vectoriel, questions-réponses sourcées | 20 % | Réalisée |
| 2. Multimodalité et fine-tuning | Modèle vision-langage, reranker adapté | 30 % | À faire (GPU) |
| **3. Agentique et MCP** | Workflow LangGraph, historique et tickets via MCP, validation humaine | 30 % | Réalisée |
| 4. Client et déploiement | Interface finale, Docker, MLOps | 20 % | À faire |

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
LangGraph, MCP (SDK Python), SQLite (données de maintenance fictives), FastAPI, Streamlit, LLM à poids ouverts exécuté en local avec Ollama (`qwen2.5:3b`, sur CPU).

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
- Une question vague (équipement non nommé) entraîne une abstention, pas une demande de précision (traité dans le mode
  Assistant, voir la partie 3).
- Le corpus synthétique donne des scores très élevés : ils prouvent que la chaîne fonctionne, pas qu'elle tiendra sur de vrais
  manuels.
- Le modèle de 3 milliards de paramètres sur CPU répond en plusieurs dizaines de secondes.

---

## 3. Partie 3 : agent, MCP et validation humaine

La partie 2 (modèle vision-langage et reranker adapté) n'est pas encore réalisée : elle demande un GPU. La partie 3 s'appuie sur
le RAG de la partie 1, avec le même LLM local en texte seul.

### 3.1 Objectif et livrables

**Critère de validation** : une demande qui combine une question documentaire, la consultation de l'historique d'un équipement et la
préparation d'un ticket produit une réponse sourcée et un brouillon de ticket, et **ne crée rien sans l'approbation explicite de
l'utilisateur sur le contenu exact**.

| Livrable | Réalisation |
|---|---|
| Serveur MCP de maintenance | `src/maintidoc/maintenance/` : 3 outils, base SQLite fictive, droits vérifiés à chaque appel |
| Workflow agentique | `src/maintidoc/agent/` : graphe LangGraph, analyse de la demande, client MCP, brouillon de ticket |
| Approbation humaine | `maintenance/approval.py` et `api/agent_routes.py` : jeton signé, lié à l'utilisateur et au contenu |
| API de l'agent | `POST /agent/ask`, `/agent/approve`, `/agent/edit`, `/agent/cancel` ; `GET /equipment/{id}/history` et `/tickets` |
| Interface | `ui/app.py` : mode « Assistant » avec brouillon modifiable et trois boutons |
| Prompt versionné | `prompts/ticket_draft_v2.yaml` |
| Tests | `tests/test_maintenance.py`, `test_mcp_roundtrip.py`, `test_agent_*.py`, `test_intent.py`, `test_concurrency.py`, `test_ui.py` |

### 3.2 Fonctionnement

**Workflow.**

```
vérifier les accès -> analyser la demande -> rechercher les sources -> consulter l'historique (MCP)
   -> construire la réponse -> brouillon de ticket -> PAUSE : approbation humaine -> création du ticket (MCP)
```

L'analyse de la demande se fait par règles (identifiant d'équipement comme P-101, mots-clés d'historique et de ticket) : c'est
rapide sur CPU et entièrement testable. Si l'équipement manque ou est ambigu, l'agent demande une précision sans rien appeler. La
recherche ne reçoit que la partie documentaire de la demande (« Que signifie ce voyant ? »), sans les consignes d'action. Avec
« si nécessaire », le brouillon n'est évité que s'il existe déjà un ticket ouvert pour l'équipement (doublon).

**Outils MCP** (serveur séparé, transport stdio) :

| Outil | Rôle |
|---|---|
| `get_equipment_history(equipment_id)` | dernières interventions |
| `get_open_tickets(equipment_id)` | tickets ouverts |
| `create_ticket(equipment_id, title, description, approval_token)` | création, refusée sans jeton valide |

**Droits.** Le serveur MCP résout l'identité de l'utilisateur et vérifie ses droits **à chaque appel**. Deux niveaux sont
distincts : les documents (groupes) et les données d'exploitation (permission du groupe et site de l'équipement). Les numéros
impairs sont sur le site A, les pairs sur le site B : `alice` accède au site A, `bob` aux sites A et B. Un équipement inexistant et un
équipement interdit donnent la même erreur.

**Approbation humaine.**

1. L'agent prépare le brouillon et **s'arrête** (pause LangGraph) : rien n'est créé.
2. L'utilisateur relit le titre et la description. Il peut les modifier (nouvelle empreinte, donc nouvelle approbation) ou annuler.
3. Au clic sur « Approuver », l'API signe un jeton lié à l'utilisateur, à l'équipement et à l'**empreinte SHA-256 du contenu exact**
   affiché, valable 15 minutes. Le LLM n'a jamais accès au secret (variable d'environnement).
4. Le serveur MCP vérifie la signature, l'expiration, l'utilisateur, l'équipement et l'empreinte. Rejouer la même approbation ne
   crée pas de doublon.

**Budgets par demande** : 3 appels MCP (dont un réservé à la création), 6 appels au modèle, 3 modifications de brouillon, et un temps
de traitement automatique (l'attente de l'humain n'en fait pas partie) fixé à 600 s sur CPU (cible du cadrage : 60 s sur GPU).

**Brouillon de ticket.** Le LLM rédige un titre et une description à partir de la partie documentaire de la demande et de la réponse
vérifiée. Le code impose l'équipement, ajoute lui-même les faits d'historique (nombre d'interventions, date la plus récente, tickets
ouverts) et les sources. Un brouillon qui contient une adresse web, un e-mail, un nombre absent des éléments fournis, ou un sujet que
le modèle n'a pas reçu (interventions, historique, tickets), est remplacé par un modèle déterministe.

**Injection.** Les outils sont appelés par le code, jamais sur décision du LLM : une instruction cachée dans un document ou dans une
réponse d'outil ne peut déclencher aucun appel. L'historique de P-103 contient volontairement une telle consigne ; elle reste du
texte, n'atteint pas le modèle de rédaction et ne modifie pas le brouillon.

### 3.3 Problèmes rencontrés et corrections

| Constat | Cause | Correction |
|---|---|---|
| Message d'erreur des outils MCP illisible | Le SDK MCP 2.x masque le détail des exceptions levées | Erreurs métier renvoyées sous forme structurée (`ok`, code, message) |
| Demande complète mal comprise : mauvaises sources, fausse « clarification » | Les consignes d'action (« consulte l'historique, prépare un ticket ») entraient dans la recherche | La recherche ne reçoit que la partie documentaire ; une clarification demandée alors que l'équipement est connu devient une abstention |
| Plantage de l'API au premier appel | Deux requêtes simultanées ouvraient chacune la base Qdrant locale, qui n'accepte qu'un client | Création protégée du client, des modèles et de l'agent ; message explicite si un autre processus tient le dossier |
| Brouillon avec une affirmation fausse sur l'historique (section 3.5) | Le modèle recevait l'historique et l'a mal interprété ; le contrôle des nombres ne voit pas le sens | Le modèle ne reçoit plus l'historique ; le code l'ajoute ; sujets non fournis refusés (prompt v2) |

### 3.4 Résultats

La suite compte **161 tests, dont 107 pour la partie 3**, sans GPU. Des parcours utilisent le **vrai serveur MCP**
en processus séparé et la vraie base. Les garanties de sécurité vérifiées :

| Garantie | Vérifiée par |
|---|---|
| Aucun ticket sans approbation | annulation, décision inconnue, absence de jeton : aucune création ; appel direct au serveur MCP avec un faux jeton refusé |
| Approbation liée au contenu et à l'utilisateur | contenu modifié, autre utilisateur, autre équipement, jeton expiré ou falsifié : refusés |
| Pas de doublon | rejeu d'une même approbation : même ticket |
| Brouillon réservé à son auteur | un autre utilisateur ne peut ni approuver, ni modifier, ni annuler |
| Droits par site | `alice` refusée sur P-102, `bob` autorisé (vrai serveur MCP) |
| Budgets | jamais plus de 3 appels MCP sur un parcours complet ; budgets modèle et temps respectés |
| Injection | consigne dans l'historique de P-103 : aucune création, brouillon propre ; brouillon d'un LLM détourné (adresse web) remplacé |
| Démarrage simultané | 8 requêtes à froid : un seul client Qdrant, un seul agent |

Chaque garde-fou a été désactivé volontairement, un par un, pour vérifier que les tests échouent (une quinzaine de cas). Sur le poste de
démonstration (Windows, Python 3.14), 154 tests passaient avant le dernier correctif du brouillon (section 3.5).

### 3.5 Démonstration

**Test 4 : demande complète avec historique et ticket.** « Quel est le seuil du voyant orange sur la pompe P-101 ? Consulte les
dernières interventions et prépare un ticket si nécessaire. » (utilisateur `alice`, mode Assistant).

![Test 4 : réponse et historique](image.png)
![Test 4 : brouillon de ticket](image-3.png)

**Observations.** Réponse **90 °C** (`manuel_pompe_p101`, page 2, `table_2_1`), tableau des quatre interventions enregistrées pour P-101
(du 2026-04-02 au 2026-01-05), puis brouillon « [P-101] Voyant orange sur pompe P-101 » avec son empreinte de contenu, ses sources et
trois boutons. « Enregistrer la modification » reste désactivé tant que le texte n'est pas modifié. Rien n'est créé à ce stade.

**Défaut observé, puis corrigé.** La description rédigée par le modèle affirmait « aucune intervention n'a été effectuée pour ce
problème depuis 2026-01-05 ». C'est faux : cette date est la **plus ancienne** des quatre interventions affichées. Le contrôle des
nombres ne l'a pas détecté, car la date existe dans les données : il vérifie la présence d'un nombre, pas son sens. Ce cas montre
pourquoi la validation humaine est indispensable. Correction : le modèle ne reçoit plus l'historique ; le code ajoute lui-même
« Historique consulté : N intervention(s), la plus récente le … » ; un brouillon qui parle d'interventions, d'historique ou de
tickets est refusé.

### 3.6 Retour sur la recherche

Un essai réel avec « Que signifie ce voyant orange sur la pompe P-101 ? » n'a pas fait trouver la signification dans le tableau.
36 questions « Que signifie le voyant orange… » ont donc été ajoutées au jeu de test, qui compte désormais 193 questions. Résultat : **Recall@5 = 0,97** (35 sur 36 ; le seul échec concerne P-101), mais la bonne page est rarement en
première position : le MRR@10 des questions documentaires passe de 1,00 à 0,91, soit environ 0,65 pour ces 36 questions (valeur
déduite). La légende de la figure et son paragraphe (page 4), qui citent aussi « voyants … orange », devancent le tableau (page 2).
C'est l'écart que le reranker de la partie 2 doit réduire.

### 3.7 Limites et suite

- Les brouillons en attente sont conservés en mémoire : un redémarrage de l'API les perd.
- L'analyse de la demande repose sur des règles (identifiants, mots-clés) : fiable et testable, mais plus rigide qu'un modèle.
- La photo n'est pas analysée dans le mode Assistant : le modèle vision-langage relève de la partie 2.
- Utilisateurs et jetons de démonstration ; transport MCP stdio avec identité en variable d'environnement (simplification locale).
  Une version de production utiliserait un fournisseur d'identité et un transport HTTP authentifié.
- Sans `MAINTIDOC_APPROVAL_SECRET`, un secret éphémère est généré à chaque démarrage de l'API.
- Le contrôle des nombres ne vérifie pas le sens (section 3.5) : la validation humaine reste la dernière barrière.
- Les scénarios du cadrage (environ 20 de consultation MCP, 20 d'accès, 20 d'injection) sont couverts par des tests automatisés, mais
  pas encore par un jeu annoté mesuré avec le vrai LLM.
- Temps de réponse sur CPU : plusieurs dizaines de secondes à quelques minutes par parcours, non mesuré précisément.

---

## 4. Exécution

```powershell
python -m venv .venv ; .\.venv\Scripts\Activate.ps1
pip install -e ".[dev,ui]"
winget install UB-Mannheim.TesseractOCR        # OCR (ajouter le français)
winget install Ollama.Ollama ; ollama pull qwen2.5:3b

python scripts/generate_corpus.py              # corpus synthétique et questions
python -m maintidoc.ingestion.pipeline ingest  # texte + images -> Qdrant
python eval/run_retrieval_eval.py              # évaluation de la recherche texte
python eval/run_image_eval.py                  # évaluation de la recherche d'images
python -m maintidoc.maintenance.seed           # base de maintenance fictive (partie 3)

uvicorn maintidoc.api.main:app --port 8000     # terminal 1
streamlit run ui/app.py                        # terminal 2
```

Utilisateurs fictifs : `alice` (groupe techniciens) et `bob` (groupe responsables, seul à lire les `rapport_interne_*`).
Pour la partie 3, `alice` accède aux équipements du site A et `bob` aux sites A et B ; choisir le mode « Assistant : historique et
ticket » dans la barre latérale de l'interface. Arrêter l'API avant `ingest` : Qdrant en mode local verrouille son dossier.