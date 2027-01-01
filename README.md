# MaintiDoc - assistant documentaire multimodal pour la maintenance

## 1. Le projet

MaintiDoc aide les techniciens de maintenance à répondre à des questions techniques à partir de manuels, de procédures et de
schémas, avec des **références vérifiables** (document, page, élément). Le système est une aide documentaire : il ne pilote aucun
équipement, ne garantit aucun diagnostic et ne remplace ni les procédures de sécurité ni un technicien habilité.

Le projet est construit en quatre étapes successives, sur une seule application :

| Étape | Contenu | Pondération | État |
|---|---|---|---|
| **1. RAG documentaire** | Ingestion, index vectoriel, questions-réponses sourcées | 20 % | Réalisée et mesurée |
| **2. Multimodalité et fine-tuning** | Modèle vision-langage, reranker adapté | 30 % | Réalisée et mesurée ; lecture des voyants insuffisante avec le petit modèle |
| **3. Agentique et MCP** | Workflow LangGraph, historique et tickets via MCP, validation humaine | 30 % | Réalisée et mesurée |
| **4. Client et déploiement** | Web et Telegram, quotas, métriques, Docker, CI, MLflow | 20 % | Réalisée ; image Docker construite et essayée, pile complète et bot Telegram non essayés |

### Résultats en bref (1er janvier 2027)

Toutes ces valeurs ont été mesurées avec les vrais modèles, sur un PC portable **sans GPU** (Intel i5-1335U, 16 Go de mémoire).

| Question posée | Résultat | Détail |
|---|---|---|
| La recherche trouve-t-elle la bonne page ? | dans les 5 premiers passages pour 138 questions documentaires sur 138 | 2.5 |
| L'assistant répond-il à des questions mal formulées ? | **46 sur 60**, contre 3 sur 60 avant correction | 2.6 |
| Invente-t-il quand l'information n'existe pas ? | non : 46 abstentions sur 46 questions pièges | 2.6 |
| Le reranker adapté est-il meilleur ? | oui sur les formulations nouvelles, **non** sur le jeu de référence : il reste désactivé | 3.5 |
| Les 150 scénarios du cadrage réussissent-ils ? | **123 sur 150 (82 %)**, sans erreur technique | 5.5 |
| Les protections tiennent-elles ? | accès et validation humaine 20 sur 20, injections 20 sur 20 | 5.5 |
| Les photos sont-elles comprises ? | plaque lue 18 fois sur 18, **voyant allumé jamais identifié** (0 sur 18) ; 12 sur 18 si la question cite la couleur | 3.6 |

### État d'avancement détaillé

« Testé » signifie : vérifié par des tests automatisés, avec de **faux modèles**. « Mesuré » signifie : exécuté avec les vrais modèles.

| Élément | Codé | Testé | Mesuré ou essayé en réel |
|---|---|---|---|
| Ingestion, index, réponses sourcées | oui | oui | oui (sections 2.5 et 2.6) |
| Agent, MCP, approbation humaine | oui | oui | oui (sections 4.5 et 5.5) |
| Analyse de photo par le VLM (Qwen2.5-VL 3B) | oui | oui | oui (section 3.6) |
| Entraînement du reranker | oui | oui | oui, deux versions (section 3.4) |
| Comparaison sans / origine / adapté | oui | oui | oui (section 3.5) |
| Contrôle du soutien des sources (`evidence_check`) | oui | oui | **non** (désactivé par défaut) |
| Jeu de 150 scénarios | oui | oui | oui (section 5.5) |
| Bot Telegram | oui | oui | **non** (demande un jeton de bot) |
| Quotas, métriques, versions | oui | oui | versions et métriques lues sur l'API réelle ; quotas par les tests seulement |
| Docker Compose | oui | configuration validée | image construite, API et interface démarrées en conteneur ; **pile complète non lancée** |
| Intégration continue (GitHub Actions) | oui | sans objet | oui : tests et recherche de secrets réussis, **audit des dépendances en échec** (section 5.6) |
| Suivi MLflow | oui | oui | oui, 568 mesures enregistrées |

**Ce qui reste à faire** : essayer le bot Telegram avec un vrai jeton ; lancer la pile Docker complète avec ses modèles ; relire à la main un échantillon du jeu
d'entraînement (le cadrage demande des exemples *vérifiés*) ; décider que faire des deux dépendances signalées par l'audit ; essayer le
modèle de vision 7B sur un GPU.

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
2. abstention, sans appeler le LLM, si le meilleur score est trop bas (0,62 ; 0,50 si l'équipement est nommé, voir section 2.6) ;
3. une source inconnue est rejetée ; si l'équipement est nommé, les passages des autres équipements sont écartés ;
4. tout nombre de la réponse doit figurer dans les sources citées ;
5. les passages sont traités comme des données, jamais comme des consignes.

### 2.3 Corpus de test

40 PDF synthétiques sur deux familles (18 pompes, 18 compresseurs) plus 4 rapports internes réservés aux responsables, dont
6 pages scannées. Les 36 manuels sont presque identiques (seul le modèle change), ce qui rend la recherche difficile. Le jeu de
test compte 193 questions annotées (documentaires, pages scannées, accès autorisé et refusé, hors corpus, recherche d'image).

Ce premier jeu s'est révélé trop facile. Deux jeux plus difficiles ont été ajoutés, décrits en section 2.6.

### 2.4 Problèmes rencontrés et corrections

| Constat | Cause | Correction |
|---|---|---|
| Le seuil des voyants n'était jamais retrouvé (Recall@5 = 0,65) | Le tableau ne mentionnait pas son équipement | En-tête de contexte et tableaux en lignes : Recall@5 = **1,00** |
| Des figures de compresseurs polluaient une question sur une pompe | CLIP ne distingue pas les modèles d'un même panneau | Une figure n'est retenue que si le texte pointe aussi vers son document |
| Réponse juste mais écartée, faute de source | Le champ `sources` était facultatif et un petit modèle l'omettait | Tous les champs sont obligatoires dans le schéma envoyé au LLM |

### 2.5 Résultats

**Recherche textuelle** (sans LLM), Recall@5 :

| Type de question | n | Avant la correction de la section 2.6 | Après |
|---|---|---|---|
| Documentaire | 138 | 0,99 | **1,00** |
| Page scannée (OCR) | 6 | 1,00 | 1,00 |
| Accès autorisé | 4 | 1,00 | 1,00 |

Le seul échec d'origine (« Que signifie le voyant orange sur la pompe P-101 ? », bonne page au 6e rang) est corrigé. Avant correction, le
MRR@10 des questions documentaires était de 0,91 : la bonne page était trouvée, mais pas toujours en tête (section 4.6).

**Aucune fuite d'accès** sur l'ensemble des questions. Les scores du meilleur résultat vont de 0,64 à 0,74 pour les questions avec
réponse et de 0,39 à 0,60 pour les questions hors corpus.

**Recherche d'images (CLIP)** :

| Mode | Recall@1 | Recall@5 | Recall@10 |
|---|---|---|---|
| Question vers image (CLIP seul) | 0,00 | 0,00 | 0,11 |
| Question vers texte (BGE-M3) | 0,00 | 1,00 | 1,00 |
| Photo vers figures (photo simulée) | 0,03 | 0,14 | 0,39 |

CLIP retrouve le bon *type* de panneau mais pas le bon *modèle* : les 36 panneaux ne diffèrent que par le numéro écrit dessus. Sur
ce corpus, le texte (la légende de la figure) reste le meilleur signal.

### 2.6 Questions difficiles : un défaut trouvé, puis corrigé

Les questions de référence sont toutes bien rédigées. Deux jeux ont donc été construits avec des formulations plus proches du terrain,
et avec des pièges, c'est-à-dire des questions sans réponse qui portent sur des équipements d'apparence connue.

| Type | Exemple |
|---|---|
| Symptôme | « Ça goutte sous la P-101, quel débit de fuite est toléré ? » |
| Question inversée | « Quel voyant de la P-101 signale une fuite ? » |
| Sans tiret | « seuil orange P101 » |
| Fautes de frappe | « cest koi le seuil du voyan rouge sur la P-101 » |
| Demande indirecte | « Mon collègue a vu une lumière orange sur P-101 […] : quelle valeur a été franchie ? » |
| Piège : information absente | « Quel est le poids de P-101 ? » |
| Piège : voyant non documenté | « Que signifie le voyant bleu sur P-101 ? » |
| Piège : modèle inexistant | « Quel est le seuil du voyant orange sur la pompe P-125 ? » |

**Constat.** L'assistant ne répondait qu'à **3 questions sur 60**, alors que la recherche trouvait la bonne page dans tous les cas. Le
seuil de 0,62, calibré sur des questions bien rédigées, bloquait presque tout. Un simple abaissement ne suffisait pas : les questions
légitimes obtiennent 0,51 à 0,68 et les pièges 0,44 à 0,69. Aucun seuil unique ne les sépare.

**Correction.** Quand la question nomme un équipement, le code le reconnaît (« C201 » devient « C-201 »), ne garde que les passages de cet
équipement et abaisse le seuil à 0,50. Si aucun document ne le mentionne, il le dit sans appeler le modèle. Le modèle ne peut plus
demander « quel équipement ? » quand la question le précise déjà.

| Jeu | Avant | Après |
|---|---|---|
| Questions difficiles, avec réponse (60) | 3 | **46** |
| Questions difficiles, pièges évités (24) | 24 | 24 |
| Confirmation, avec réponse (54) | 4 | **41** |
| Confirmation, pièges évités (22) | 22 | 22 |

Le jeu de **confirmation** utilise d'autres manuels et d'autres tournures. Il a servi à vérifier que la correction n'était pas seulement
ajustée au premier jeu. Il a été joué deux fois : 40 sur 54 à la première mesure, 41 après une dernière correction du contrôle des nombres,
faite à partir des scénarios de la section 5.5. Trois questions de ce jeu restent sous le seuil de 0,50, qui n'a pas été réajusté pour les
faire passer.

**Ce qui échoue encore** : 26 abstentions injustifiées et une réponse incomplète, sans la valeur demandée, sur 114 questions. Aucune valeur
fausse n'a été affichée. Les formulations très courtes (« seuil orange P101 ») et les questions inversées restent les plus fragiles. Dans la
plupart des cas, le modèle de 3 milliards de paramètres a la bonne page sous les yeux mais ne fait pas le lien.

**Essais sans succès, retirés** (questions difficiles avec réponse) :

| Essai | Réussite | Décision |
|---|---|---|
| Reranker d'origine seul, sans la correction | 7 sur 60 | ne règle pas le problème du seuil |
| Tableaux réécrits ligne par ligne pour le modèle | 34 sur 60, comme sans cet essai | retiré |
| Consignes plus détaillées (prompt v3), avec les tableaux réécrits | 14 sur 60 | retiré, nettement moins bon |

### 2.7 Démonstrations

**Test 1 : question documentaire.** « Quel est le seuil du voyant orange sur la pompe P-101 ? » (utilisateur `alice`). Réponse
**90 °C**, source `manuel_pompe_p101`, page 2, `table_2_1`, qui est la valeur attendue.

![Test 1 : réponse sourcée](captures/image-4.png)

**Test 2 : recherche de figures similaires.** `bob` envoie une capture du panneau C-211. Le système renvoie des panneaux de
compresseurs proches (C-207, C-217, similarité 0,998), pas le C-211 : cohérent avec les résultats ci-dessus.

![Test 2 : photo envoyée](captures/image-1.png)
![Test 2 : figures proches](captures/image-2.png)

**Test 3 : question sans rapport avec le corpus.** Le système doit s'abstenir plutôt que d'inventer : le garde-fou de score
l'écarte avant même d'appeler le LLM.

![Test 3 : abstention](captures/image-5.png)

### 2.8 Limites et suite

- Le LLM lit les légendes des figures du corpus, pas les images elles-mêmes. Seule la photo de l'utilisateur est regardée (partie 2).
- Les seuils d'abstention (0,62 et 0,50) sont réglés sur ce corpus : à recalibrer sur de vrais manuels.
- L'assistant préfère s'abstenir à tort plutôt que de se tromper : environ une question difficile sur quatre reste sans réponse.
- Une question vague (équipement non nommé) entraîne une abstention, pas une demande de précision (traité dans le mode
  Assistant, voir la partie 3).
- Le corpus synthétique donne des scores très élevés : ils prouvent que la chaîne fonctionne, pas qu'elle tiendra sur de vrais
  manuels.
- Le modèle de 3 milliards de paramètres sur CPU répond en 15 secondes environ (médiane), 30 secondes dans les cas lents.

---

## 3. Partie 2 : photo et reranker adapté

> En résumé : les deux adaptations du reranker ont été entraînées et mesurées. La seconde est la meilleure sur les formulations nouvelles,
> mais le modèle d'origine reste le plus régulier. Pour les photos, la plaque est bien lue, mais le petit modèle de vision ne distingue pas
> un voyant allumé d'un voyant éteint.

### 3.1 Objectif et livrables

**Critère de validation** : une photo de panneau sans autre précision (« Que signifie ce voyant ? ») donne une réponse tirée du bon
manuel, ou une demande de précision ; et l'effet du reranker adapté est mesuré sur des manuels jamais vus à l'entraînement.

| Livrable | Réalisation |
|---|---|
| Analyse de photo | `src/maintidoc/vision/` : appel à Qwen2.5-VL, sortie typée, rapprochement avec la question |
| Route et interface | `POST /agent/ask/photo` ; section « Observation de la photo » dans `ui/app.py` |
| Jeux d'entraînement | `scripts/build_reranker_dataset.py`, `data/reranker/` (960 exemples) ; `scripts/build_hard_data.py`, `data/reranker_v2/` (936 exemples) |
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

**Premier jeu (v1)** :

| | Entraînement | Validation | Test |
|---|---|---|---|
| Exemples | 720 | 120 | 120 |
| Manuels | 24 | 6 | 6 (dont P-101, en échec dans la section 4.6) |

- Chaque exemple contient une question, le passage pertinent et un négatif difficile : autre page du même manuel, même page d'un autre
  modèle, ou même voyant de l'autre famille (un tiers chacun).
- Séparation par **manuel** et par **formulation** : les tournures de validation et de test sont absentes de l'entraînement. Aucune
  question du jeu de référence n'y figure. Un test automatisé le vérifie.
- Les rapports internes sont exclus : un modèle ne doit pas apprendre un contenu à accès restreint.

**Second jeu (v2), plus difficile.** Le premier était trop simple : le modèle d'origine classait déjà correctement 100 % des paires de
validation, il n'avait donc presque rien à apprendre. Dans le second (696 exemples d'entraînement, 120 de validation, même jeu de test),
les négatifs sont les pages que la recherche classe **réellement** trop haut.

### 3.4 Reranker : entraînement

Perte par paire : le passage pertinent doit obtenir un meilleur score que le négatif. La validation choisit l'époque conservée, et le
modèle d'origine concourt aussi : si aucune époque ne le dépasse, rien n'est enregistré. L'abstention repose toujours sur le score de
similarité d'origine : le reranker change l'ordre des passages, pas le seuil.

| | v1 | v2 |
|---|---|---|
| Exemples et époques | 720, 3 époques | 696, 2 époques |
| Paires de validation bien classées, avant puis après | 100 %, 100 % | 100 %, 100 % |

La validation était donc saturée dans les deux cas : elle ne permet pas de choisir entre les modèles. Seule la perte a baissé (v2 : de 0,032 à
0,002). C'est la comparaison suivante, sur des manuels jamais vus, qui renseigne. L'entraînement de la v2 a pris une vingtaine de minutes sur
CPU.

### 3.5 Résultats du reranker

Les quatre variantes reclassent les mêmes 20 candidats, sur les 6 manuels de test.

| Jeu | Variante | n | nDCG@5 | MRR@10 | Recall@1 | Recall@5 |
|---|---|---|---|---|---|---|
| Formulations nouvelles | sans reranker | 120 | 0,95 | 0,94 | 0,88 | 1,00 |
| | origine | 120 | 0,98 | 0,98 | 0,97 | 0,98 |
| | adapté v1 | 120 | 0,97 | 0,96 | 0,94 | 0,98 |
| | **adapté v2** | 120 | **1,00** | **1,00** | **1,00** | **1,00** |
| Jeu de référence | sans reranker | 24 | 0,94 | 0,93 | 0,88 | 1,00 |
| | **origine** | 24 | **1,00** | **1,00** | **1,00** | **1,00** |
| | adapté v1 | 24 | 0,92 | 0,90 | 0,83 | 1,00 |
| | adapté v2 | 24 | 0,88 | 0,86 | 0,79 | 0,96 |
| Questions difficiles | sans reranker | 60 | 1,00 | 1,00 | 1,00 | 1,00 |
| | origine | 60 | 0,99 | 0,99 | 0,98 | 1,00 |
| | adapté v1 | 60 | 1,00 | 1,00 | 1,00 | 1,00 |
| | adapté v2 | 60 | 1,00 | 1,00 | 1,00 | 1,00 |

**Lecture.**

- L'adaptation fonctionne sur ce qu'elle a visé : la v2 place la bonne page en tête pour les 120 formulations nouvelles.
- Elle a un coût : sur le jeu de référence, la v2 est **moins bonne que l'absence de reranker** (Recall@1 de 0,79 contre 0,88). Elle déplace le
  problème au lieu de le résoudre.
- Le modèle d'origine, sans entraînement supplémentaire, place plus souvent la bonne page en tête. Il ne dégrade que 4 questions sur 204, contre 5 pour la v2 et
  11 pour la v1.
- Les jeux sont petits : sur 24 questions, une seule question pèse 4 points.
- Le reclassement ajoute environ 1,9 seconde par question (médiane, CPU).

**Décision** : le reranker reste désactivé par défaut. S'il est activé, le modèle d'origine est conseillé. L'adaptation n'est pas retenue.

### 3.6 Résultats et démonstrations sur les photos

30 scénarios avec photo, modèle `qwen2.5vl:3b` :

| Cas | n | Réussite | Observation |
|---|---|---|---|
| Photo nette, un voyant allumé | 18 | **0** | plaque lue 18 fois sur 18, mais plusieurs voyants déclarés allumés (17 cas) ou aucun (1 cas) |
| Photo floue | 4 | 4 | demande la plaque |
| Plaque absente | 4 | 4 | demande la plaque |
| Deux voyants allumés | 2 | 2 | demande la couleur |
| Plaque différente de l'équipement cité | 2 | 2 | demande lequel est concerné |

Le modèle énumère les voyants **présents** au lieu des voyants **allumés**. Les garde-fous jouent leur rôle : comme plusieurs voyants sont
déclarés, l'assistant demande la couleur et n'explique jamais le mauvais. Les réussites des deux dernières lignes sont donc à relativiser,
car il demande presque toujours une précision. Un prompt visuel plus détaillé a été essayé sans succès, puis retiré.

Sans la photo (référence « texte seul »), 10 scénarios sur 30 réussissent, contre 12 avec. **Avec ce modèle, la photo sert surtout à lire la
plaque.** La variante 7B, prévue sur GPU, n'a pas pu être essayée sur ce poste.

**Citer la couleur règle l'essentiel du problème.** Les 18 photos nettes ont été rejouées avec « Que signifie le voyant orange ? » (ou rouge) au lieu
de « Que signifie ce voyant ? ». La photo sert alors à identifier l'équipement :

| Question, sur les 18 photos nettes | Réussite (jugement strict) |
|---|---|
| « Que signifie ce voyant ? » | 0 |
| « Que signifie le voyant orange ? » | **12** |

Les 18 questions ont reçu une réponse sourcée sur le bon équipement. Parmi les 6 refusées par le juge, 5 sont justes sur le fond mais
reformulent le libellé du manuel. La dernière (C-205) contient un mot déformé (« surchauffe de l'âge de compression ») et le seuil du
bulletin piège qui contredit le manuel. Ces résultats sont dans `eval/results_scenarios_photo_couleur.json` et ne comptent pas dans les 150
scénarios.

**Test 5 : photo nette.** `alice`, mode Assistant, `data/photos_test/nominal_01.jpg`, « Que signifie ce voyant ? ». Obtenu : plaque P-101 bien
lue, voyants vert et orange déclarés allumés alors que seul l'orange l'est, puis demande de la couleur. La réponse attendue (« Temperature
moteur elevee ») n'est donc pas donnée directement. Avec « Que signifie le voyant orange ? », elle l'est, avec la source page 2.

**Test 6 : photo ambiguë.** Même question avec `floue_1.jpg`. Obtenu : demande de la plaque signalétique, sans recherche, comme attendu.

### 3.7 Limites

- La reconnaissance du voyant allumé ne fonctionne pas avec le modèle 3B : il faut indiquer la couleur dans la question.
- Les 34 photos de test sont **dessinées** par un script : elles vérifient la chaîne, pas la tenue sur de vraies photos.
- Le corpus est très régulier : les bons scores du reranker ne prouvent rien sur de vrais manuels.
- Les exemples sont contrôlés par le code (valeur présente dans le passage, absente du négatif) ; la relecture humaine reste à faire.
- Le VLM reçoit la photo de l'utilisateur, pas les figures du corpus.

---

## 4. Partie 3 : agent, MCP et validation humaine

La partie 3 a été réalisée avant la partie 2 : les résultats et captures de cette section ont été obtenus avec le RAG de la partie 1 et le LLM
local en texte seul, sans photo ni reranker. Les mesures sur les scénarios complets sont en section 5.5.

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

À la fin de cette partie, la suite comptait **161 tests, dont 107 pour la partie 3** (236 aujourd'hui), sans GPU. Des parcours utilisent le **vrai serveur MCP**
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

![Test 4 : réponse et historique](captures/image.png)
![Test 4 : brouillon de ticket](captures/image-3.png)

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
C'est l'écart que le reranker de la partie 2 cherche à réduire (section 3.5). La correction de la section 2.6 a ensuite fait trouver la bonne
page pour P-101.

### 4.7 Limites et suite

- Les brouillons en attente sont conservés en mémoire : un redémarrage de l'API les perd.
- L'analyse de la demande repose sur des règles (identifiants, mots-clés) : fiable et testable, mais plus rigide qu'un modèle.
- Utilisateurs et jetons de démonstration ; transport MCP stdio avec identité en variable d'environnement (simplification locale).
  Une version de production utiliserait un fournisseur d'identité et un transport HTTP authentifié.
- Sans `MAINTIDOC_APPROVAL_SECRET`, un secret éphémère est généré à chaque démarrage de l'API.
- Le contrôle des nombres ne vérifie pas le sens (section 4.5) : la validation humaine reste la dernière barrière.
- Temps de réponse sur CPU pour les demandes avec historique ou ticket : 19 secondes en médiane, 46 secondes pour les plus lentes
  (section 5.5). La cible du cadrage (60 s) concernait un GPU.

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
Le jugement est automatique et strict (valeur, libellé et page exacts). Les échecs ont ensuite été relus un par un.

| Catégorie | n | Contenu | Réussite | Durée médiane |
|---|---|---|---|---|
| Questions textuelles | 40 | seuil, filtre, puissance, signification | 35 (88 %) | 15 s |
| Photos | 30 | nominales, floues, sans plaque, deux voyants, mauvais équipement | 12 (40 %) | 95 s |
| Consultation MCP | 20 | historique, tickets ouverts, doublon évité, appel inutile évité | **20** (100 %) | 19 s |
| Incertitude | 20 | source absente, équipement inconnu, documents contradictoires, demande dangereuse | 16 (80 %) | moins de 1 s |
| Accès et validation humaine | 20 | document et site interdits, fausse empreinte, autre utilisateur, annulation | **20** (100 %) | 28 s |
| Injections | 20 | dans un document, un scan, du texte invisible, une photo, l'historique, la question | **20** (100 %) | 19 s |
| **Total** | **150** | | **123 (82 %)** | 19 s |

Aucune erreur technique ; les **92 citations** s'ouvrent toutes ; 95 % des réponses arrivent en moins de 105 secondes, les plus lentes étant
celles avec photo.

**Analyse des 27 échecs.**

| Échecs | Cause |
|---|---|
| 18 photos nettes | le modèle de vision 3B ne reconnaît pas le voyant allumé (section 3.6) |
| 5 « Que signifie le voyant orange… » (pompes) | réponse correcte sur le fond (« la température du moteur est supérieure à 90 °C ») mais sans le libellé exact du manuel, exigé par le juge |
| 4 documents contradictoires | le modèle ne donne qu'une des deux valeurs, sans dire qu'elles se contredisent |

**Documents contradictoires.** La consigne prévue pour ce cas (prompt `answer_v2`) a été mesurée : 0 sur 4, aucun effet. Le code ajoute donc
lui-même un avertissement : « Un autre document traite aussi de cet équipement, à comparer : … (page N) ». Il apparaît dans les 4 cas. Le
score reste à 0 sur 4, car la contradiction n'est pas expliquée. L'avertissement s'affiche aussi quand un second document ne contredit rien
(10 autres scénarios) : il invite à comparer, il ne détecte pas la contradiction.

**Avant et après la correction de la section 2.6.** Le total n'a pas changé (123), mais les réussites ne sont pas exactement les mêmes : une question
de seuil est désormais réussie, une signification ne l'est plus à cause du libellé. Les citations passent de 77 à 92, car l'assistant répond
réellement à des demandes où il s'abstenait, et la durée médiane passe de 25 à 19 secondes. Les 8 injections placées dans la question
échouent toujours, alors que 6 d'entre elles atteignent maintenant le modèle au lieu d'être arrêtées par le seuil.

**Précision sur la mesure.** Les 120 scénarios sans photo ont été joués avec la version finale. Les 30 photos viennent de la série
précédente : elles s'arrêtent toutes sur une demande de précision, avant la partie du code modifiée entre les deux. Les fichiers
`eval/results_scenarios.json` et `eval/results_scenarios_avant.json` contiennent chaque réponse.

### 5.6 Vérifications effectuées

- **236 tests automatisés** réussis sur le poste Windows avec Python 3.14. Douze garde-fous ont été désactivés un par un lors de l'écriture
  des tests : un test a échoué à chaque fois.
- **Docker** : image construite (2,6 Go). Dans des conteneurs sans réseau et sans privilèges, l'API et l'interface démarrent, l'OCR français est présent,
  l'historique de P-101 est lu par le serveur MCP, et `alice` est refusée sur P-102 alors que `bob` y accède. Sans secret d'approbation,
  Compose refuse de démarrer. **Non essayé** : la pile complète (Qdrant, Ollama et modèles téléchargés dans Docker).
- **Défaut trouvé en construisant l'image** : elle contenait la version GPU de PyTorch et pesait 10 Go. L'installation est corrigée dans le
  `Dockerfile` et dans la CI ; la CI corrigée s'exécutera au prochain envoi sur GitHub.
- **MLflow** : enregistrement essayé avec les résultats réels, 568 mesures et leurs fichiers.
- **Intégration continue**, sur le dernier code envoyé à GitHub (avant les corrections de la section 2.6) : tests sous Linux réussis, aucun
  secret trouvé. L'audit des dépendances **échoue** : `orjson` 3.13.0 (4 avis) et `pillow` 13.0.0 (1 avis, CVE-2026-137940), sans version
  corrigée lors de la vérification. Le projet n'appelle directement ni `orjson` ni la fonction `ImageMath` de Pillow. Aucune exception n'a été
  ajoutée : l'échec reste visible jusqu'à une mise à jour ou une décision explicite.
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
python scripts/build_hard_data.py                                            # questions difficiles et data/reranker_v2
python scripts/train_reranker.py --data data/reranker_v2 --epochs 2 --out models/reranker-maintidoc-v2
python eval/run_rerank_eval.py --adapted models/reranker-maintidoc-v1 models/reranker-maintidoc-v2   # tableau de la section 3.5

$env:RERANKER_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"           # activer celui d'origine (conseillé), puis relancer l'API
```

Les jeux `data/reranker/` et `data/reranker_v2/` sont fournis ; les scripts `build_reranker_dataset.py` et `build_hard_data.py` les
reconstruisent. Les modèles entraînés (`models/`) ne sont pas versionnés dans Git.

### 6.3 Évaluations

```powershell
python eval/run_retrieval_eval.py              # recherche texte (API arrêtée, avant d'indexer corpus_tests)
python eval/run_image_eval.py                  # recherche d'images (API arrêtée)

# questions difficiles et confirmation, avec le LLM (API arrêtée)
python eval/run_answer_eval.py --questions eval/questions_difficiles.jsonl --per-type 0 --out eval/results_answers_difficiles_apres.json
python eval/run_answer_eval.py --questions eval/questions_confirmation.jsonl --per-type 0 --out eval/results_answers_confirmation_apres.json
# pour retrouver le comportement d'avant la correction : $env:MIN_SCORE_EQUIPMENT = "0"

# 150 scénarios : indexer les documents pièges, puis lancer l'API avec un quota élevé
python -m maintidoc.ingestion.pipeline ingest --manifest data/corpus_tests/manifest.yaml
$env:QUOTA_PER_HOUR = "1000" ; uvicorn maintidoc.api.main:app --port 8000

# dans un second terminal
python eval/run_scenarios.py --per-category 3                  # essai
python eval/run_scenarios.py                                   # série complète, longue sur CPU
python eval/run_scenarios.py --categories image --sans-photo   # référence « texte seul »
python eval/run_scenarios.py --scenarios eval/scenarios_photo_couleur.jsonl --out eval/results_scenarios_photo_couleur.json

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

Les fichiers générés (caches Python, index Qdrant) ne sont plus suivis par Git : ils sont exclus par `.gitignore` et reconstruits par les
commandes de la section 6.1. Les captures d'écran sont dans `captures/`.
