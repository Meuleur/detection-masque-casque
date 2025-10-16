# app.py
# Détection simple (Masque / Casque) : CLIP zéro-shot + (option) YOLOv8n -> crop tête -> CLIP
# - Upload image, prédiction, feedback, log CSV
# - Casque : YOLO(person) -> crops tête -> CLIP (court-circuit si "casque" fort)

import os
from datetime import datetime

import streamlit as st
from PIL import Image
from transformers import pipeline

# ----------------------------
# Config & utils
# ----------------------------
LOG_PATH = "predictions_log.csv"


def ensure_log_header():
    if not os.path.exists(LOG_PATH):
        with open(LOG_PATH, "w", encoding="utf-8") as f:
            f.write(
                "real_ts,task,image_name,predicted,confidence,used_yolo,"
                "conf_threshold,margin_pct,pos_score,neg_score,feedback,note\n"
            )


def log_prediction_row(
    *,
    task,
    image_name,
    predicted,
    confidence,
    used_yolo,
    conf_threshold,
    margin_pct,
    pos_score,
    neg_score,
    feedback,
    note,
):
    ensure_log_header()
    now = datetime.now().isoformat(timespec="seconds")
    safe_note = (note or "").replace("\n", " ").replace(",", " ")
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(
            f"{now},{task},{image_name},{predicted},{confidence:.4f},{int(used_yolo)},"
            f"{conf_threshold},{margin_pct},{pos_score:.4f},{neg_score:.4f},{feedback},{safe_note}\n"
        )


@st.cache_resource(show_spinner=False)
def get_zero_shot_pipeline():
    # CLIP zero-shot; CPU pour compat mac
    return pipeline(
        "zero-shot-image-classification",
        model="openai/clip-vit-base-patch32",
        device="cpu",
    )


# ----------------------------
# YOLO (optionnel) : on charge YOLOv8n (COCO) par défaut
# ----------------------------
def load_yolo(model_path: str | None):
    try:
        from ultralytics import YOLO

        if model_path and os.path.exists(model_path):
            return YOLO(model_path)
        # fallback : modèle générique COCO (person = classe 0)
        return YOLO("yolov8n.pt")
    except Exception as e:
        print("⚠️ YOLO not loaded:", e)
        return None


def head_crop_from_box(img: Image.Image, xyxy):
    # crop le haut (50%) d'une bbox
    w, h = img.size
    x1, y1, x2, y2 = map(int, xyxy)
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return None
    cy = y1 + int(0.5 * (y2 - y1))
    return img.crop((x1, y1, x2, cy))


def yolo_person_then_clip_helmet(img: Image.Image, clf, yolo, helmet_threshold=0.75):
    """
    YOLOv8n détecte les personnes (classe 0), on crop le haut (tête),
    puis CLIP décide 'helmet' vs 'no helmet' sur chaque crop.
    Retourne (is_helmet, confidence_max).
    """
    if yolo is None:
        return False, 0.0

    res = yolo.predict(img, imgsz=640, conf=0.4, classes=[0], verbose=False)  # person
    boxes = getattr(res[0], "boxes", None)
    if boxes is None or len(boxes) == 0:
        return False, 0.0

    # prompts casque robustes
    labels = [
        "a construction worker wearing a safety helmet hard hat",
        "a person without any safety helmet hard hat",
        "a person wearing a baseball cap without a helmet",
        "a portrait with hair visible and no helmet",
    ]

    best = 0.0
    for b in boxes:
        xyxy = b.xyxy[0].tolist()
        head = head_crop_from_box(img, xyxy)
        if head is None:
            continue
        out = clf(head, candidate_labels=labels)
        score = 0.0
        for o in out:
            if o["label"] == labels[0]:
                score = float(o["score"])
                break
        best = max(best, score)

    return (best >= helmet_threshold), best


# ----------------------------
# UI
# ----------------------------
st.set_page_config(
    page_title="Détection simple – Masque/Casque", page_icon="🖼️", layout="centered"
)
st.title("🖼️ Détection simple sur image")
st.caption(
    "Zéro-shot CLIP pour **Masque**. Pour **Casque** : YOLO(person) → crop tête → CLIP. Feedback + log CSV."
)

with st.sidebar:
    st.header("⚙️ Paramètres")
    task = st.selectbox("Tâche", ["Masque", "Casque"], index=0)

    # Calibration
    conf_threshold = st.slider("Seuil de confiance (%)", 50, 99, 80)
    margin_pct = st.slider("Marge minimale entre classes (%)", 0, 40, 10)

    st.markdown("---")
    st.markdown("**YOLO optionnel**")
    yolo_path_ui = st.text_input(
        "Chemin poids YOLO (.pt) (laisser vide pour yolov8n.pt)", value=""
    )
    st.markdown("---")

uploaded = st.file_uploader("Uploader une image (JPG/PNG)", type=["jpg", "jpeg", "png"])
colL, colR = st.columns([1, 1])

if uploaded:
    image = Image.open(uploaded).convert("RGB")
    colL.image(image, caption=f"Aperçu – {uploaded.name}", width="stretch")

    run = colR.button("🔎 Lancer la prédiction", width="stretch")

    if run:
        clf = get_zero_shot_pipeline()

        # Charge YOLO (si demandé)
        yolo = load_yolo(yolo_path_ui if yolo_path_ui.strip() else None)

        # 1) Libellés/mapping selon la tâche
        if task == "Masque":
            candidates = [
                "a photo of a person wearing a face mask",
                "a photo of a person without a face mask",
            ]
            mapping = {
                "a photo of a person wearing a face mask": "masque",
                "a photo of a person without a face mask": "pas masque",
            }
            pos_key, neg_key = "masque", "pas masque"
        else:  # Casque
            candidates = [
                "an industrial worker wearing a certified safety helmet hard hat with chin strap",
                "a person without any safety helmet or hard hat visible",
                "a person wearing a baseball cap or beanie without any safety helmet",
                "a portrait with hair visible and no helmet or hard hat",
                "a motorcycle rider wearing a full-face helmet with visor down",
            ]
            mapping = {
                "an industrial worker wearing a certified safety helmet hard hat with chin strap": "casque",
                "a person without any safety helmet or hard hat visible": "pas casque",
                "a person wearing a baseball cap or beanie without any safety helmet": "pas casque",
                "a portrait with hair visible and no helmet or hard hat": "pas casque",
                "a motorcycle rider wearing a full-face helmet with visor down": "casque",
            }
            pos_key, neg_key = "casque", "pas casque"

        with st.spinner("Inférence du modèle..."):
            # CLIP sur l'image globale (sert pour Masque + fallback Casque)
            results = clf(image, candidate_labels=candidates)

        # 2) Agrégation des scores
        scores_raw = {r["label"]: float(r["score"]) for r in results}
        scores = {}
        for lbl, sc in scores_raw.items():
            k = mapping.get(lbl, lbl)
            scores[k] = max(sc, scores.get(k, 0.0))

        pos_score = scores.get(pos_key, 0.0)
        neg_score = scores.get(neg_key, 0.0)

        # 3) Casque : veto "masque" (réduit faux positifs si masque médical)
        if task == "Casque":
            mask_labels = [
                "a photo of a person wearing a face mask",
                "a photo of a person without a face mask",
            ]
            mask_res = clf(image, candidate_labels=mask_labels)
            mask_scores = {m["label"]: float(m["score"]) for m in mask_res}
            mask_prob = mask_scores.get("a photo of a person wearing a face mask", 0.0)
            if (mask_prob * 100) >= (pos_score * 100 + margin_pct):
                pos_score = 0.0
                neg_score = max(neg_score, mask_prob)

        # 4) Casque : tentative YOLO(person) -> crop tête -> CLIP
        used_yolo = False
        if task == "Casque" and yolo is not None:
            is_helmet, yolo_conf = yolo_person_then_clip_helmet(
                image, clf, yolo, helmet_threshold=0.75
            )
            if is_helmet:
                predicted, score = "casque", yolo_conf
                used_yolo = True
                st.info(f"✅ YOLO(person)+CLIP(head) → casque ({yolo_conf*100:.1f}%)")
            else:
                st.info("⚙️ Pas de casque via YOLO(person)+CLIP(head), fallback CLIP global...")

        # 5) Décision CLIP (seulement si YOLO n'a pas tranché)
        if not used_yolo:
            if (pos_score * 100) >= conf_threshold and ((pos_score - neg_score) * 100) >= margin_pct:
                predicted, score = pos_key, pos_score
            elif (neg_score * 100) >= conf_threshold and ((neg_score - pos_score) * 100) >= margin_pct:
                predicted, score = neg_key, neg_score
            else:
                predicted, score = neg_key, max(pos_score, neg_score)
                st.warning("Prédiction incertaine (marge ou confiance insuffisante)")

        # 6) Affichage
        st.subheader("Résultat")
        st.metric(label="Prédiction", value=predicted, delta=f"confiance {score*100:.1f}%")

        # Détails scores CLIP (image globale)
        st.markdown("#### Détails des scores (CLIP global)")
        for k in sorted(scores.keys()):
            st.write(f"- **{k}** : {scores[k]*100:.1f}%")

        # 7) Mémoriser la prédiction pour le feedback (persistant entre reruns)
        st.session_state["last_pred"] = {
            "task": task,
            "image_name": uploaded.name if uploaded else "",
            "predicted": predicted,
            "confidence": float(score),
            "used_yolo": bool(used_yolo),
            "conf_threshold": int(conf_threshold),
            "margin_pct": int(margin_pct),
            "pos_score": float(pos_score),
            "neg_score": float(neg_score),
        }

# ✅ 8) Feedback : en dehors de `if run:` pour survivre au rerun du clic
st.markdown("---")
st.markdown("### 🗳️ Feedback utilisateur")
c1, c2 = st.columns([1, 1])
with c1:
    good = st.button("✅ Correct", width="stretch")
with c2:
    bad = st.button("❌ Incorrect", width="stretch")
note = st.text_input("Commentaire (optionnel)")

if good or bad:
    lp = st.session_state.get("last_pred")
    if not lp:
        st.error("Aucune prédiction en mémoire. Lance d'abord une prédiction.")
    else:
        fb = "correct" if good else "incorrect"
        log_prediction_row(
            task=lp["task"],
            image_name=lp["image_name"],
            predicted=lp["predicted"],
            confidence=lp["confidence"],
            used_yolo=lp["used_yolo"],
            conf_threshold=lp["conf_threshold"],
            margin_pct=lp["margin_pct"],
            pos_score=lp["pos_score"],
            neg_score=lp["neg_score"],
            feedback=fb,
            note=note,
        )
        st.success("Merci ! Feedback enregistré dans predictions_log.csv ✅")
        with open(LOG_PATH, "rb") as f:
            st.download_button(
                "⬇️ Télécharger le CSV",
                data=f.read(),
                file_name="predictions_log.csv",
                mime="text/csv",
            )

# Message d’accueil si aucune image
if not uploaded:
    st.info("Charge une image pour commencer.")

st.markdown("---")
st.caption("Tech: Streamlit · Transformers (CLIP) · YOLOv8n (person) · Journal CSV.")
