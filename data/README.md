# Données
Source principale : https://www.kaggle.com/datasets/puneet6060/intel-image-classification
Télécharger localement selon les conditions Kaggle. Conserver seg_test comme test officiel et séparer seg_train en train/validation stratifiés ; seg_pred n'est pas un test étiqueté. Sauvegarder mapping, manifeste, seed et contrôles de doublons. Ne pas commiter les images brutes ou les secrets.
Perturbations : dériver les augmentations de train uniquement ; conserver un test perturbé séparé. Test externe facultatif : Places365/SUN397, vérifier accès, droits et alignement de classes. Documenter provenance et taille réellement obtenue.
