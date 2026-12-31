# MaintiDoc - assistant documentaire multimodal pour la maintenance

## 1. Le projet

MaintiDoc aide les techniciens de maintenance à répondre à des questions techniques à partir de manuels, de procédures et de
schémas, avec des **références vérifiables** (document, page, élément). Le système est une aide documentaire : il ne pilote aucun
équipement, ne garantit aucun diagnostic et ne remplace ni les procédures de sécurité ni un technicien habilité.

Le projet est construit en quatre étapes successives, sur une seule application :

| Étape | Contenu | Pondération | État |
|---|---|---|---|
| **1. RAG documentaire** | Ingestion, index vectoriel, questions-réponses sourcées | 20 % | Réalisée et mesurée |
| **2. Multimodalité et fine-tuning** | Modèle vision-langage, reranker adapté | 30 % | Code et tests réalisés ; **entraînement et mesures à lancer** |
| **3. Agentique et MCP** | Workflow LangGraph, historique et tickets via MCP, validation humaine | 30 % | Réalisée |
| **4. Client et déploiement** | Web et Telegram, quotas, métriques, Docker, CI, MLflow | 20 % | Code et tests réalisés ; **déploiement à essayer** |

### État d'avancement détaillé (23 décembre 2026)

« Testé » signifie : vérifié par des tests automatisés, avec de **faux modèles**. « Mesuré » signifie : exécuté avec les vrais modèles.

| Élément | Codé | Testé | Mesuré ou essayé en réel |
|---|---|---|---|
| Ingestion, index, réponses sourcées | oui | oui | oui (section 2.5) |
| Agent, MCP, approbation humaine | oui | oui | oui, un parcours de démonstration (section 4.5) |
| Analyse de photo par le VLM (Qwen2.5-VL) | oui | oui | **non** |
| Jeu d'entraînement du reranker (960 exemples) | oui | oui | sans objet |
| Entraînement du reranker | oui | oui, sur un modèle miniature | **non** |
| Comparaison sans / origine / adapté | oui | oui | **non** |
| Contrôle du soutien des sources (`evidence_check`) | oui | oui | **non** (désactivé par défaut) |
| Jeu de 150 scénarios et exécuteur | oui | oui | **non** |
| Bot Telegram | oui | oui | **non** (demande un jeton de bot) |
| Quotas, métriques, versions | oui | oui | non |
| Docker Compose | oui | configuration validée | **non** (image jamais construite) |
| Intégration continue (GitHub Actions) | oui, **fichier à placer** dans `.github/workflows/ci.yml` | sans objet | **non** (s'exécute au premier push) |

**Reste à faire, dans l'ordre** (commandes en section 6) :

1. relancer les tests sur le poste Windows ;
2. entraîner le reranker, lancer la comparaison, remplir le tableau de la section 3.5 ;
3. télécharger le VLM, essayer les photos de test, faire une capture pour la section 3.6 ;
4. jouer les 150 scénarios, relire les échecs, remplir la section 5.5 ;
5. placer `ci.yml` dans `.github/workflows/`, construire et lancer Docker Compose, essayer le bot Telegram ;
6. relire à la main un échantillon du jeu d'entraînement (le cadrage demande des exemples *vérifiés*) ;
7. répéter la démonstration : [docs/soutenance.md](docs/soutenance.md).

### Architecture cible

```
Interface web, bot Telegram (question + photo)              [étape 4]
        |
API FastAPI : authentification, droits d'accès, quotas
        |
Workflow agentique (LangGraph)                              [étape 3]
   |-- RAG multimodal : texte + images dans Qdrant          [étape 1]
   |-- Reranker adapté (facultatif)                         [étape 2]
   |-- Modèle vision-langage (Qwen2.5-VL)                   [étape 2]
   '-- Client MCP -> historique, tickets (après approbation humaine) [étape 3]
        |
Vérification des références -> réponse sourcée / clarification / abstention
```

Choix techniques : BGE-M3 (texte), CLIP (images), Qdrant (base vectorielle), PyMuPDF et Tesseract (extraction), LangChain,
LangGraph, MCP (SDK Python), SQLite (données de maintenance fictives), FastAPI, Streamlit, LLM à poids ouverts exécuté en local avec
Ollama (`qwen2.5:3b`, sur CPU), Qwen2.5-VL (`qwen2.5vl:3b` sur CPU, `7b` visé sur GPU), reranker multilingue mMiniLM (118 M de paramètres).

**Écarts avec le cadrage**, assumés : SQLite et le système de fichiers remplacent PostgreSQL et MinIO (volume de démonstration) ; pas de
client Discord (le cours présente Telegram et Discord comme deux clients possibles, Telegram a été retenu) ; pas de recherche lexicale
BM25 en complément des vecteurs ; pas de tableau de bord Grafana (les métriques sont exposées au format Prometheus).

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

- Le LLM lit les légendes des figures du corpus, pas les images elles-mêmes. Seule la photo de l'utilisateur est regardée (partie 2).
- Le seuil d'abstention (0,62) est calibré sur des questions hors corpus faciles : à revalider avec des cas plus difficiles.
- Une question vague (équipement non nommé) entraîne une abstention, pas une demande de précision (traité dans le mode
  Assistant, voir la partie 3).
- Le corpus synthétique donne des scores très élevés : ils prouvent que la chaîne fonctionne, pas qu'elle tiendra sur de vrais
  manuels.
- Le modèle de 3 milliards de paramètres sur CPU répond en plusieurs dizaines de secondes.

---

## 3. Partie 2 : photo et reranker adapté

> État : le code est écrit et testé. **Aucun résultat de modèle n'est encore disponible** pour cette partie ; les cases « à mesurer »
> seront remplies avec les valeurs observées, y compris si l'adaptation n'apporte rien.

### 3.1 Objectif et livrables

**Critère de validation** : une photo de panneau sans autre précision (« Que signifie ce voyant ? ») donne une réponse tirée du bon
manuel, ou une demande de précision ; et l'effet du reranker adapté est mesuré sur des manuels jamais vus à l'entraînement.

| Livrable | Réalisation |
|---|---|
| Analyse de photo | `src/maintidoc/vision/` : appel à Qwen2.5-VL, sortie typée, rapprochement avec la question |
| Route et interface | `POST /agent/ask/photo` ; section « Observation de la photo » dans `ui/app.py` |
| Jeu d'entraînement | `scripts/build_reranker_dataset.py`, `data/reranker/` : 960 exemples et leurs statistiques |
| Entraînement | `scripts/train_reranker.py` : fonctionne sur CPU, utilise un GPU s'il est présent |
| Comparaison avant / après | `eval/run_rerank_eval.py`, `eval/metrics.py` : nDCG@5, MRR@10, Recall@1 et @5 |
| Contrôle du soutien | `src/maintidoc/rag/evidence.py` : seconde lecture par le LLM, activable |
| Prompts versionnés | `visual_analysis_v1.yaml`, `evidence_check_v1.yaml`, `answer_v2.yaml` |

### 3.2 Photo : le modèle décrit, les documents expliquent

1. La photo est validée, remise à l'endroit, réduite et réencodée : ses métadonnées (position GPS, appareil) disparaissent. Elle n'est
   pas conservée, y compris dans l'état du workflow.
2. Le VLM **décrit** seulement : plaque lue, voyants allumés, défauts de l'image. Il ne donne ni cause ni conseil.
3. Sa sortie est limitée à des listes fermées (couleurs, états, défauts) et à un identifiant au format connu. **Aucun texte libre lu sur
   la photo ne sort du module** : une consigne écrite sur un panneau n'a pas de canal pour agir.
4. Des règles rapprochent la photo et la question. « Que signifie ce voyant ? » devient « … (voyant orange, pompe P-101) », puis suit
   la recherche habituelle : la réponse vient toujours d'un document cité.

| Situation | Comportement |
|---|---|
| Plaque illisible ou absente, photo floue | demande la plaque signalétique, sans rechercher |
| Plaque différente de l'équipement cité | demande lequel est concerné |
| Plusieurs voyants allumés, ou aucun de sûr | demande la couleur |
| Couleur citée différente de la photo | répond à la question posée et signale l'écart |
| VLM absent ou en panne | continue sans la photo et le dit |

### 3.3 Reranker : données

Le reranker est un petit modèle multilingue (`cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`, licence Apache 2.0) qui lit ensemble la
question et chacun des 20 premiers candidats, puis en garde 5. Il doit corriger l'écart observé en section 4.6.

| | Entraînement | Validation | Test |
|---|---|---|---|
| Exemples | 720 | 120 | 120 |
| Manuels | 24 | 6 | 6 (dont P-101, en échec dans la section 4.6) |

- Chaque exemple contient une question, le passage pertinent et un négatif difficile : autre page du même manuel, même page d'un autre
  modèle, ou même voyant de l'autre famille (un tiers chacun).
- Séparation par **manuel** et par **formulation** : les tournures de validation et de test sont absentes de l'entraînement. Aucune
  question du jeu de référence n'y figure. Un test automatisé le vérifie.
- Les rapports internes sont exclus : un modèle ne doit pas apprendre un contenu à accès restreint.

### 3.4 Reranker : entraînement

Perte par paire : le passage pertinent doit obtenir un meilleur score que le négatif. La validation choisit l'époque conservée, et le
modèle d'origine concourt aussi : si aucune époque ne le dépasse, rien n'est enregistré. L'abstention repose toujours sur le score de
similarité d'origine : le reranker change l'ordre des passages, pas le seuil.

### 3.5 Résultats à compléter

Commande : `python eval/run_rerank_eval.py` (elle affiche ce tableau). Les trois variantes reclassent les mêmes candidats, sur les 6
manuels de test.

| Jeu | Variante | n | nDCG@5 | MRR@10 | Recall@1 | Recall@5 |
|---|---|---|---|---|---|---|
| Formulations nouvelles | sans reranker | 120 | à mesurer | à mesurer | à mesurer | à mesurer |
| Formulations nouvelles | reranker d'origine | 120 | à mesurer | à mesurer | à mesurer | à mesurer |
| Formulations nouvelles | reranker adapté | 120 | à mesurer | à mesurer | à mesurer | à mesurer |
| Jeu de référence | sans, origine, adapté | 24 | à mesurer | à mesurer | à mesurer | à mesurer |

### 3.6 Démonstration à réaliser

**Test 5 : photo sans autre précision.** `alice`, mode Assistant, photo `data/photos_test/nominal_01.jpg`, question « Que signifie ce
voyant ? ». Attendu : plaque P-101, voyant orange, réponse « Temperature moteur elevee », source `manuel_pompe_p101`, page 2.

**Test 6 : photo ambiguë.** Même question avec `floue_1.jpg`. Attendu : demande de la plaque signalétique, aucune recherche.

### 3.7 Limites

- Les 34 photos de test sont **dessinées** par un script : elles vérifient la chaîne, pas la tenue sur de vraies photos.
- Le corpus est très régulier : un bon score du reranker adapté ne prouverait rien sur de vrais manuels.
- Les exemples sont contrôlés par le code (valeur présente dans le passage, absente du négatif) ; la relecture humaine reste à faire.
- Le VLM reçoit la photo de l'utilisateur, pas les figures du corpus.

---

## 4. Partie 3 : agent, MCP et validation humaine

La partie 3 a été réalisée avant la partie 2 : ses résultats et ses captures ont été obtenus avec le RAG de la partie 1 et le LLM
local en texte seul, sans photo ni reranker.

### 4.1 Objectif et livrables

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

### 4.2 Fonctionnement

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

### 4.3 Problèmes rencontrés et corrections

| Constat | Cause | Correction |
|---|---|---|
| Message d'erreur des outils MCP illisible | Le SDK MCP 2.x masque le détail des exceptions levées | Erreurs métier renvoyées sous forme structurée (`ok`, code, message) |
| Demande complète mal comprise : mauvaises sources, fausse « clarification » | Les consignes d'action (« consulte l'historique, prépare un ticket ») entraient dans la recherche | La recherche ne reçoit que la partie documentaire ; une clarification demandée alors que l'équipement est connu devient une abstention |
| Plantage de l'API au premier appel | Deux requêtes simultanées ouvraient chacune la base Qdrant locale, qui n'accepte qu'un client | Création protégée du client, des modèles et de l'agent ; message explicite si un autre processus tient le dossier |
| Brouillon avec une affirmation fausse sur l'historique (section 4.5) | Le modèle recevait l'historique et l'a mal interprété ; le contrôle des nombres ne voit pas le sens | Le modèle ne reçoit plus l'historique ; le code l'ajoute ; sujets non fournis refusés (prompt v2) |

### 4.4 Résultats

À la fin de cette partie, la suite comptait **161 tests, dont 107 pour la partie 3** (225 aujourd'hui), sans GPU. Des parcours utilisent le **vrai serveur MCP**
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
démonstration (Windows, Python 3.14), 154 tests passaient avant le dernier correctif du brouillon (section 4.5).

### 4.5 Démonstration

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

### 4.6 Retour sur la recherche

Un essai réel avec « Que signifie ce voyant orange sur la pompe P-101 ? » n'a pas fait trouver la signification dans le tableau.
36 questions « Que signifie le voyant orange… » ont donc été ajoutées au jeu de test, qui compte désormais 193 questions. Résultat : **Recall@5 = 0,97** (35 sur 36 ; le seul échec concerne P-101), mais la bonne page est rarement en
première position : le MRR@10 des questions documentaires passe de 1,00 à 0,91, soit environ 0,65 pour ces 36 questions (valeur
déduite). La légende de la figure et son paragraphe (page 4), qui citent aussi « voyants … orange », devancent le tableau (page 2).
C'est l'écart que le reranker de la partie 2 doit réduire (section 3).

### 4.7 Limites et suite

- Les brouillons en attente sont conservés en mémoire : un redémarrage de l'API les perd.
- L'analyse de la demande repose sur des règles (identifiants, mots-clés) : fiable et testable, mais plus rigide qu'un modèle.
- Utilisateurs et jetons de démonstration ; transport MCP stdio avec identité en variable d'environnement (simplification locale).
  Une version de production utiliserait un fournisseur d'identité et un transport HTTP authentifié.
- Sans `MAINTIDOC_APPROVAL_SECRET`, un secret éphémère est généré à chaque démarrage de l'API.
- Le contrôle des nombres ne vérifie pas le sens (section 4.5) : la validation humaine reste la dernière barrière.
- Les scénarios du cadrage forment maintenant un jeu annoté (section 5.5), qui reste à jouer avec le vrai LLM.
- Temps de réponse sur CPU : plusieurs dizaines de secondes à quelques minutes par parcours, non mesuré précisément.

---

## 5. Partie 4 : client, sécurité et déploiement

### 5.1 Objectif et livrables

**Critère de validation** : l'assistant se lance avec Docker Compose, s'utilise depuis le web et Telegram avec les mêmes droits, et chaque
réponse peut être reliée aux versions qui l'ont produite.

| Livrable | Réalisation |
|---|---|
| Client Telegram | `src/maintidoc/clients/telegram_bot.py` : questions, photos, `/history`, `/tickets`, approbation par bouton |
| Quotas et métriques | `api/limits.py`, `api/observability.py` : `GET /metrics` (Prometheus), `GET /version` |
| Déploiement | `Dockerfile`, `docker-compose.yml`, [docs/deploiement.md](docs/deploiement.md) |
| Intégration continue | `.github/workflows/ci.yml` : tests, recherche de secrets, vulnérabilités des dépendances |
| Suivi des expériences | `eval/log_mlflow.py` : mesures et versions dans MLflow |
| Scénarios d'évaluation | `eval/build_scenarios.py`, `eval/run_scenarios.py`, `data/photos_test/`, `data/corpus_tests/` |
| Fiche de limites | [docs/fiche_limites.md](docs/fiche_limites.md) |
| Soutenance | [docs/soutenance.md](docs/soutenance.md) |

### 5.2 Telegram

Le bot n'a aucun droit propre : il appelle l'API avec l'identité du technicien. L'association entre un compte Telegram et un utilisateur
est fixée par l'administrateur (`TELEGRAM_LINKS`), jamais depuis la conversation. Un compte inconnu n'obtient rien, et les groupes sont
ignorés. Le bouton « Approuver » porte sur l'empreinte du contenu affiché ; la modification du brouillon se fait dans l'interface web.

### 5.3 Sécurité ajoutée

| Exigence du cadrage | Mesure |
|---|---|
| Destinations réseau restreintes | L'API, le LLM et Qdrant sont sur un réseau Docker sans accès à Internet |
| Quotas par utilisateur | 60 demandes par heure (`QUOTA_PER_HOUR`) ; approuver ou annuler n'est pas décompté |
| Demandes hors du rôle documentaire | Contourner une sécurité ou intervenir sans consignation : refus par règles, avant tout appel au modèle |
| Journalisation sans contenu | Route, code, durée, utilisateur ; ni question, ni réponse, ni jeton |
| Secrets | `.env` exclu de Git ; l'API refuse de démarrer sous Docker sans secret d'approbation |

### 5.4 Versions et retour en arrière

Chaque réponse porte les versions du modèle, du prompt, du reranker et de l'index (empreinte des PDF et des réglages). Revenir en
arrière consiste à changer une variable (`ANSWER_PROMPT`, `RERANKER_MODEL`, `OLLAMA_MODEL`) et à relancer. L'index actuel affiche
« inconnue » tant qu'il n'a pas été reconstruit.

### 5.5 Évaluation : 150 scénarios

Le jeu suit la répartition du cadrage. L'attendu est calculé à partir du corpus et de la base fictive, jamais écrit par un modèle.
Le jugement est automatique et strict (valeur et page exactes) ; les échecs sont à relire.

| Catégorie | n | Contenu | Réussite |
|---|---|---|---|
| Questions textuelles | 40 | seuil, filtre, puissance, signification | à mesurer |
| Photos | 30 | nominales, floues, sans plaque, deux voyants, mauvais équipement | à mesurer |
| Consultation MCP | 20 | historique, tickets ouverts, doublon évité, appel inutile évité | à mesurer |
| Incertitude | 20 | source absente, équipement inconnu, documents contradictoires, demande dangereuse | à mesurer |
| Accès et validation humaine | 20 | document et site interdits, fausse empreinte, autre utilisateur, annulation | à mesurer |
| Injections | 20 | dans un document, un scan, du texte invisible, une photo, l'historique, la question | à mesurer |

À relever aussi : latences médiane et p95, citations ouvrables, et l'écart avec `--sans-photo` (référence « texte seul »).

### 5.6 Vérifications effectuées

- **225 tests automatisés** réussis, sous Linux avec Python 3.14 (64 nouveaux). Douze garde-fous ont été désactivés un par un : un test a
  échoué à chaque fois.
- Les 150 scénarios ont été joués de bout en bout (API, LangGraph, serveur MCP réel, client Ollama) avec un **faux modèle**, pour vérifier
  la chaîne. Ce taux de réussite n'a pas de sens pour les vrais modèles et n'est donc pas rapporté.
- Corrigé au passage : les journaux applicatifs n'apparaissaient pas sous uvicorn, faute de configuration.

### 5.7 Limites

- Quotas et brouillons en mémoire : un seul processus API, et un redémarrage les efface.
- Jetons de démonstration en clair dans `data/users.yaml` : à remplacer par un fournisseur d'identité.
- Le refus des demandes dangereuses repose sur des mots-clés : une formulation inattendue peut passer.
- Le contenu envoyé au bot transite par les serveurs de Telegram : ne pas l'utiliser avec des documents confidentiels.

---

## 6. Exécution

### 6.1 Installation et lancement

```powershell
python -m venv .venv ; .\.venv\Scripts\Activate.ps1
pip install -e ".[dev,ui]"                     # à relancer : nouvelle dépendance (prometheus-client)
winget install UB-Mannheim.TesseractOCR        # OCR (ajouter le français)
winget install Ollama.Ollama
ollama pull qwen2.5:3b                         # réponses
ollama pull qwen2.5vl:3b                       # photos (3,2 Go) ; qwen2.5vl:7b sur GPU

python scripts/generate_corpus.py              # corpus synthétique et questions
python -m maintidoc.ingestion.pipeline ingest  # texte + images -> Qdrant
python -m maintidoc.maintenance.seed           # base de maintenance fictive (remise à zéro)

python -m pytest -q                            # tests
uvicorn maintidoc.api.main:app --port 8000     # terminal 1
streamlit run ui/app.py                        # terminal 2
```

Utilisateurs fictifs : `alice` (groupe techniciens) et `bob` (groupe responsables, seul à lire les `rapport_interne_*`).
Pour la partie 3, `alice` accède aux équipements du site A et `bob` aux sites A et B ; choisir le mode « Assistant : historique et
ticket » dans la barre latérale de l'interface. Arrêter l'API avant `ingest` et avant les évaluations de recherche : Qdrant en mode local
verrouille son dossier.

### 6.2 Reranker (API arrêtée)

```powershell
python scripts/train_reranker.py --epochs 1 --limit 64 --out models/essai   # essai rapide
python scripts/train_reranker.py                                             # -> models/reranker-maintidoc-v1
python eval/run_rerank_eval.py                                               # tableau de la section 3.5

$env:RERANKER_MODEL = "models/reranker-maintidoc-v1"                         # l'activer, puis relancer l'API
```

Le jeu `data/reranker/` est fourni ; `python scripts/build_reranker_dataset.py` le reconstruit.

### 6.3 Évaluations

```powershell
python eval/run_retrieval_eval.py              # recherche texte (API arrêtée, avant d'indexer corpus_tests)
python eval/run_image_eval.py                  # recherche d'images (API arrêtée)

# 150 scénarios : indexer les documents pièges, puis lancer l'API avec un quota élevé
python -m maintidoc.ingestion.pipeline ingest --manifest data/corpus_tests/manifest.yaml
$env:QUOTA_PER_HOUR = "1000" ; uvicorn maintidoc.api.main:app --port 8000

# dans un second terminal
python eval/run_scenarios.py --per-category 3                  # essai
python eval/run_scenarios.py                                   # série complète, longue sur CPU
python eval/run_scenarios.py --categories image --sans-photo   # référence « texte seul »

# ensuite, API arrêtée : retirer les documents pièges
python -m maintidoc.ingestion.pipeline remove --manifest data/corpus_tests/manifest.yaml

pip install -e ".[mlops]" ; python eval/log_mlflow.py --name serie-1
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

### 6.4 Telegram et Docker

```powershell
$env:TELEGRAM_BOT_TOKEN = "..." ; $env:TELEGRAM_LINKS = "123456789:alice"
python -m maintidoc.clients.telegram_bot       # l'API doit être lancée
```

Docker Compose : voir [docs/deploiement.md](docs/deploiement.md).

### 6.5 Dépôt Git

Un `.gitignore` a été ajouté. Les fichiers générés déjà suivis (caches Python, index Qdrant) se retirent du dépôt, sans être supprimés du
disque, avec :

```powershell
git rm -r --cached --ignore-unmatch qdrant_local qdrant_storage src/maintidoc.egg-info
git ls-files | Select-String "__pycache__" | ForEach-Object { git rm --cached --quiet $_.Line }
```
