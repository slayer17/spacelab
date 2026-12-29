# SpaceLab — Scanner « Magic »

Application (HTML + OpenCV.js, emballée en APK Android avec Capacitor) qui lit une photo de plateau Space Lab :
10 cartes Lab, états des Capsules, cartes Projet sous le plateau, puis calcule le score.

- `www/` : l'application web (c'est ce fichier `index.html` qu'on modifie)
  - `opencv.js`, `orb_data.js` (60 cartes de référence), `project_orb_data.js` (8 cartes Projet)
- `android/`, `capacitor.config.json`, `package.json` : projet Android (ne pas toucher d'habitude)
- `ci/debug.keystore` : clé de signature de **test** (standard, mot de passe public `android`), pour que chaque APK se mette à jour par-dessus le précédent

## Obtenir l'APK
Chaque modification dans `scanner/` lance la construction (onglet **Actions**). L'APK est ensuite sur la page
**Releases → « SpaceLab Magic — dernier APK »** : ouvre cette page sur le téléphone et télécharge `SpaceLab-Magic.apk`.

## Tester sur PC
Ouvrir `scanner/www/index.html` dans Chrome (ajouter `?magic=0` à l'adresse pour l'ancien calcul complet, plus lent).
