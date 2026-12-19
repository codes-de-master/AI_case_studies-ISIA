EXPORT PNG POUR LES RAPPORTS
Structure : output/<catégorie>/<ID COCO sur 12 chiffres>/<type-analyse>.png
180 couples catégorie/image ; 11 PNG de base + 4 PNG CLIP-Seg par couple, soit 2700 PNG au total.
138 couples possèdent des données humaines ; 42 ont des PNG signalant leur indisponibilité.

image_originale : pixels originaux convertis en PNG.
gradcam_carte, gradeclip_carte : cartes d’attribution.
gradcam_superposition, gradeclip_superposition : cartes sur l’image originale.
ground_truth_duree : somme des durées des 10 sujets, lissage sigma=40 pixels.
ground_truth_non_ponderee : somme des fixations (1 par fixation), même lissage.
ground_truth_duree_superposition : carte humaine pondérée sur l’image.
fixations_humaines : points colorés par participant ; rayon des points constant.
comparaison : planche individuelle à six panneaux.
metriques : tableau PNG des scores ; metriques.csv contient leurs valeurs numériques.

Les cartes sont normalisées indépendamment pour l’affichage uniquement. Une même couleur ne signifie pas une même valeur brute entre cartes. Le modèle ne prédit pas une durée absolue. Les métriques sont recalculées à partir des cartes prédites sauvegardées et des données humaines natives, sans utiliser les PNG comme données numériques. Les cartes ne sont pas de nouvelles inférences CLIP.

Les CSV globaux, la sensibilité sans fixation initiale, la référence interhumaine et le protocole se trouvent à la racine. Les catégories avec espaces conservent leurs noms exacts.

COMPARAISON CLIP-SEG : clipseg_carte.png, clipseg_superposition.png, comparaison_trois_modeles.png et metriques_trois_modeles.png. Voir index_trois_modeles.html et ../comparaison_CLIPSeg/rapport_comparaison.html.
