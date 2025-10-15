
# Détection Masque / Casque – CLIP + YOLOv8 (Streamlit)

App simple de **détection visuelle** sur image unique :

* **Masque** (port du masque) via **CLIP zéro-shot** sur l’image globale.
* **Casque** (EPI / hard hat) via **pipeline hybride** : **YOLOv8 (person)** → **crop tête** → **CLIP** (avec fallback CLIP global + “veto masque”).
* UI Streamlit, seuils ajustables, retour utilisateur (boutons Correct / Incorrect).

> ⚠️ Remarque : la brique “log CSV” est prévue dans l’UI mais **n’écrit pas encore** de fichier dans cette version. Voir la section *Feuille de route*.

---

## ✨ Fonctionnalités

* Upload d’image **JPG/PNG** et aperçu.
* Sélecteur de tâche : **Masque** ou **Casque**.
* **Seuil de confiance** (%) et **marge minimale** (%) configurables.
* **Option YOLO** : poids par défaut `yolov8n.pt` (COCO) ou chemin custom `.pt`.
* Logique **Casque** robuste :

  * CLIP global multi-libellés (helmet / no-helmet, casquettes, portraits, etc.).
  * **Veto “masque”** pour réduire les faux positifs quand un masque médical est détecté.
  * **YOLO(person)** → crop du **haut de la bbox** (≈ 50 %) pour ne garder que la tête → **CLIP** “helmet vs no-helmet”.
* Feedback rapide de l’utilisateur (✅/❌ + commentaire).

---

## 🧠 Comment ça marche (résumé technique)

* **Masque**
  CLIP zéro-shot (`openai/clip-vit-base-patch32`) sur 2 prompts :

  * `"a photo of a person wearing a face mask"` → **masque**
  * `"a photo of a person without a face mask"` → **pas masque**

* **Casque**

  1. CLIP global avec un set élargi de labels (casque certifié, pas de casque, casquette/bonnet, portrait sans casque, moto intégral).
  2. **Veto masque** : si la proba “face mask” dépasse la proba “casque” de plus que la **marge** configurée, on invalide “casque”.
  3. **YOLOv8(person)** → pour chaque personne, on **crop la tête** (haut de bbox) et on repasse CLIP avec des prompts “helmet vs no-helmet”.
  4. Décision finale par **seuil de confiance** + **marge** (sinon fallback “pas casque”).

---

## 📦 Prérequis & installation

```bash
# Créer l’environnement
python -m venv .venv
# macOS/Linux
source .venv/bin/activate
# Windows
# .venv\Scripts\activate

# Mises à jour & deps
pip install --upgrade pip
pip install streamlit pillow transformers ultralytics

# (Option CPU – PyTorch)
pip install torch torchvision torchaudio --extra-index-url https://download.pytorch.org/whl/cpu
```

> 💡 Sur première exécution, `transformers`/`ultralytics` téléchargeront les poids nécessaires (CLIP / YOLO).

---

## ▶️ Lancement

```bash
streamlit run app.py
```

* Ouvrir l’URL locale indiquée par Streamlit.
* Dans la **sidebar** : choisir la tâche, régler les **seuils**, fournir éventuellement un **poids YOLO** personnalisé (`.pt`).
* Uploader une image et cliquer **“Lancer la prédiction”**.

---

## ⚙️ Paramètres clés (UI)

* **Seuil de confiance (%)**
  Confiance minimale pour accepter une classe (par défaut 80 %).
* **Marge minimale entre classes (%)**
  Écart minimal entre la proba de la classe prédite et l’alternative (par défaut 10 %).
* **Poids YOLO (.pt)**
  Laisser vide pour utiliser `yolov8n.pt` (COCO).
  Fournir un chemin si vous avez un modèle custom (ex. entraîné “helmet”).

---


## 🙏 Crédits

* [Hugging Face Transformers] – **CLIP** `openai/clip-vit-base-patch32`.
* [Ultralytics YOLOv8] – détection **person** (classe COCO).
* **Streamlit** – interface rapide pour prototypage ML.

---

