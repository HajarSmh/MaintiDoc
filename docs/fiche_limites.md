# Fiche de limites et conditions d'utilisation

## Usages autorisés

- Retrouver une information écrite dans les manuels indexés, avec sa page.
- Consulter l'historique et les tickets des équipements de son site.
- Préparer un ticket, relu et approuvé par son auteur.

## Usages exclus

- Piloter un équipement, poser un diagnostic garanti ou décider d'une remise en service.
- Remplacer une procédure de sécurité, une consignation ou un technicien habilité.
- Contourner un dispositif de sécurité : la demande est refusée.

## Équipements couverts

18 pompes centrifuges (P-101 à P-118) et 18 compresseurs à vis (C-201 à C-218), **tous fictifs**. Hors de cette liste, l'assistant doit
s'abstenir.

## Risques connus

| Risque | Protection | Ce qui reste possible |
|---|---|---|
| Réponse fausse mais bien rédigée | source obligatoire, nombres vérifiés, abstention sous un seuil | un nombre exact employé avec un mauvais sens |
| Photo mal lue | sortie typée, demande de précision en cas de doute, mention « à confirmer » | une plaque lue de travers mais au bon format ; avec le modèle 3B, le voyant allumé n'est **pas** reconnu : citer sa couleur |
| Documents contradictoires | avertissement ajouté par le code quand un autre document traite du même équipement | une seule des deux valeurs est donnée, sans dire qu'elles se contredisent : lire les deux documents |
| Abstention à tort | seuil adapté quand l'équipement est nommé | environ une question mal formulée sur quatre reste sans réponse : reformuler avec l'équipement et le mot du manuel |
| Consigne cachée dans un document ou une photo | outils appelés par le code seul, sources traitées comme des données | une formulation influencée dans le texte de la réponse |
| Accès à un document réservé | filtre dans la requête, revérifié avant citation et ouverture | dépend de groupes correctement renseignés |
| Ticket non voulu | approbation liée à l'utilisateur et au contenu exact | une approbation donnée sans relire |

L'absence d'échec dans les tests ne garantit pas la sécurité du système.

## Conditions avant un usage réel

1. Remplacer les jetons de démonstration par un fournisseur d'identité.
2. Mesurer la recherche, les photos et le seuil d'abstention sur de vrais manuels et de vraies photos.
3. Vérifier les licences des modèles. `qwen2.5:3b` est publié sous **licence de recherche Qwen** : adapté à un projet d'études, à remplacer
   pour un usage commercial. Contrôler aussi celle de la variante 3B de Qwen2.5-VL sur sa page officielle.
4. Fixer la durée de conservation des journaux avec le responsable des données (Docker : 3 fichiers de 10 Mo par service).
5. Ne pas envoyer de documents confidentiels par Telegram.
