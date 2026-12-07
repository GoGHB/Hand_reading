import hashlib
import io
import json
import math
import os
import random
from datetime import datetime

import cv2
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from ultralytics import YOLO

# --- Page Config ---
st.set_page_config(
    page_title="AI Palmistry & Future Forecast",
    page_icon="🔮",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Modern Dark UI Styling ---
st.markdown(
    """
    <style>
        .stApp {
            background: radial-gradient(circle at top left, #1b1636 0%, #0d1117 55%, #07090e 100%);
            color: #e6edf3;
        }
        .hero-box {
            background: linear-gradient(135deg, rgba(124, 58, 237, 0.22), rgba(236, 72, 153, 0.14));
            border: 1px solid rgba(255, 255, 255, 0.12);
            border-radius: 18px;
            padding: 1.5rem 2rem;
            margin-bottom: 1.4rem;
        }
        .hero-title {
            font-size: 2rem;
            font-weight: 800;
            margin: 0;
            background: linear-gradient(90deg, #c4b5fd, #f472b6, #34d399);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }
        .hero-sub { color: #a1a1aa; margin-top: 0.4rem; font-size: 0.98rem; }
        .forecast-card {
            background: linear-gradient(145deg, rgba(255, 255, 255, 0.05), rgba(124, 58, 237, 0.08));
            border: 1px solid rgba(167, 139, 250, 0.25);
            border-radius: 16px;
            padding: 1.2rem 1.4rem;
            margin-bottom: 1rem;
        }
        .line-card {
            background: rgba(255, 255, 255, 0.04);
            border: 1px solid rgba(255, 255, 255, 0.09);
            border-radius: 14px;
            padding: 1.1rem 1.3rem;
            margin-bottom: 0.7rem;
        }
        .badge {
            display: inline-block;
            padding: 0.2rem 0.65rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
        }
        .pill {
            display: inline-block;
            background: rgba(255, 255, 255, 0.07);
            border: 1px solid rgba(255, 255, 255, 0.12);
            border-radius: 8px;
            padding: 0.2rem 0.6rem;
            font-size: 0.8rem;
            margin-right: 0.4rem;
            margin-bottom: 0.4rem;
            color: #d1d5db;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# --- Constants ---
Q_TABLE_FILE = "rl_q_table.json"
FEEDBACK_LOG_FILE = "feedback_log.csv"
NLP_MODEL_FILE = "palmistry_nlp_model.pkl"
DEFAULT_CSV_FILES = ["indian_palmistry_ml_dataset.csv", "indian_palmistry_ml_dataset_4.csv"]
REQUIRED_COLS = {"category", "feature_name", "location", "condition", "interpretation", "life_domain", "sentiment"}
ACTIONS = ["Book ML Prediction", "Modern Future Forecast", "Actionable Guidance"]

LINE_META = {
    "Head-Line": {"color": (56, 189, 248), "hex": "#38bdf8", "title": "🧠 Head-Line (Career & Intellect)"},
    "Heart-Line": {"color": (244, 114, 182), "hex": "#f472b6", "title": "❤️ Heart-Line (Love & Marriage)"},
    "Life-Line": {"color": (52, 211, 153), "hex": "#34d399", "title": "🌿 Life-Line (Health & Destiny)"},
}


# --- RL Agent (Contextual Bandit) ---
class PalmistryRLAgent:
    def __init__(self, q_file=Q_TABLE_FILE, alpha=0.25, epsilon=0.20):
        self.q_file = q_file
        self.alpha = alpha
        self.epsilon = epsilon
        self.q_table = self._load()

    def _load(self):
        if os.path.exists(self.q_file):
            try:
                with open(self.q_file, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                return {}
        return {}

    def _save(self):
        with open(self.q_file, "w", encoding="utf-8") as f:
            json.dump(self.q_table, f, indent=2)

    def _ensure(self, state):
        if state not in self.q_table:
            self.q_table[state] = {a: {"q": 0.0, "n": 0} for a in ACTIONS}

    def select_action(self, state):
        self._ensure(state)
        if random.random() < self.epsilon:
            return random.choice(ACTIONS), "Explore"
        q_vals = {a: self.q_table[state][a]["q"] for a in ACTIONS}
        max_q = max(q_vals.values())
        best = [a for a, q in q_vals.items() if q == max_q]
        return random.choice(best), "Exploit"

    def update(self, state, action, reward):
        self._ensure(state)
        old_q = self.q_table[state][action]["q"]
        new_q = old_q + self.alpha * (reward - old_q)
        self.q_table[state][action]["q"] = round(new_q, 4)
        self.q_table[state][action]["n"] += 1
        self._save()
        return new_q


def log_feedback(state, line_name, action, reward, label, comment=""):
    row = pd.DataFrame([{
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "state": state,
        "line_name": line_name,
        "style": action,
        "feedback": label,
        "reward": reward,
        "comment": comment.strip(),
    }])
    header = not os.path.exists(FEEDBACK_LOG_FILE)
    row.to_csv(FEEDBACK_LOG_FILE, mode="a", header=header, index=False, encoding="utf-8")


# --- Model 1 & Model 2 Loaders ---
@st.cache_resource
def load_yolo_model(path="best.pt"):
    return YOLO(path)


def train_nlp_bundle(df: pd.DataFrame):
    df = df.copy()
    df["combined_input"] = (
        df["category"].fillna("") + " " +
        df["feature_name"].fillna("") + " " +
        df["location"].fillna("") + " " +
        df["condition"].fillna("")
    )
    X = df["combined_input"]
    y = df["sentiment"].fillna("Neutral")

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
    clf = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), stop_words="english")),
        ("lr", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ])
    clf.fit(X_tr, y_tr)
    acc = accuracy_score(y_te, clf.predict(X_te))

    # Full dataset par final fit
    clf.fit(X, y)
    vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
    mat = vec.fit_transform(X)

    bundle = {
        "sentiment_model": clf,
        "retriever_vec": vec,
        "tfidf_matrix": mat,
        "df": df[["feature_name", "condition", "interpretation", "life_domain", "sentiment"]],
    }
    joblib.dump(bundle, NLP_MODEL_FILE)
    return bundle, acc


def init_nlp_bundle():
    if os.path.exists(NLP_MODEL_FILE):
        try:
            return joblib.load(NLP_MODEL_FILE)
        except Exception:
            pass
    for csv_name in DEFAULT_CSV_FILES:
        if os.path.exists(csv_name):
            try:
                df = pd.read_csv(csv_name)
                if REQUIRED_COLS.issubset(df.columns):
                    bundle, _ = train_nlp_bundle(df)
                    return bundle
            except Exception:
                pass
    return None


# --- Vision Geometry & Rendering ---
def render_segmentation(image_rgb, results, alpha=0.55, show_boxes=False, show_labels=True, selected_classes=None):
    overlay = image_rgb.copy()
    h, w = image_rgb.shape[:2]
    detections, combined_masks, draw_items = [], {}, []
    res = results[0]

    if res.masks is None or res.boxes is None:
        return image_rgb.copy(), detections, combined_masks

    masks = res.masks.data.cpu().numpy()
    boxes = res.boxes
    names = res.names

    # Pass 1: sabhi masks ko overlay par apply karein
    for i in range(len(boxes)):
        cls_id = int(boxes.cls[i].item())
        conf = float(boxes.conf[i].item())
        cls_name = names.get(cls_id, str(cls_id))
        if selected_classes and cls_name not in selected_classes:
            continue

        color = LINE_META.get(cls_name, {}).get("color", (250, 204, 21))
        mask = cv2.resize(masks[i], (w, h), interpolation=cv2.INTER_LINEAR)
        binary_mask = mask > 0.5
        overlay[binary_mask] = color

        combined_masks[cls_name] = (
            binary_mask.copy()
            if cls_name not in combined_masks
            else np.logical_or(combined_masks[cls_name], binary_mask)
        )
        detections.append({"name": cls_name, "conf": conf})
        draw_items.append((cls_name, conf, color, binary_mask, boxes.xyxy[i].tolist()))

    # Ek hi baar smooth blend karein
    output = cv2.addWeighted(overlay, alpha, image_rgb, 1 - alpha, 0)

    # Pass 2: crisp contours, boxes aur labels draw karein
    for cls_name, conf, color, binary_mask, xyxy in draw_items:
        contours, _ = cv2.findContours(binary_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(output, contours, -1, color, 2)
        x1, y1, x2, y2 = map(int, xyxy)
        if show_boxes:
            cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)
        if show_labels:
            label = f"{cls_name} {conf*100:.1f}%"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            ly = max(y1 - 8, th + 6)
            cv2.rectangle(output, (x1, ly - th - 6), (x1 + tw + 8, ly + 4), color, -1)
            cv2.putText(output, label, (x1 + 4, ly - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (15, 23, 42), 2, cv2.LINE_AA)

    return output, detections, combined_masks


def analyze_line_geometry(binary_mask, img_shape):
    h, w = img_shape
    img_diag = math.hypot(w, h)
    contours, _ = cv2.findContours(binary_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    valid = [c for c in contours if cv2.contourArea(c) > 25] or contours
    largest = max(valid, key=cv2.contourArea)
    arc_len = cv2.arcLength(largest, True) / 2.0
    norm_length = arc_len / img_diag

    pts = largest.reshape(-1, 2)
    if len(pts) >= 2:
        step = max(1, len(pts) // 80)
        sample = pts[::step]
        diff = sample[:, None, :] - sample[None, :, :]
        chord_len = float(np.max(np.hypot(diff[:, :, 0], diff[:, :, 1])))
    else:
        chord_len = arc_len

    curvature = arc_len / max(chord_len, 1.0)
    length_label = "Long" if norm_length >= 0.28 else ("Medium" if norm_length >= 0.16 else "Short")
    curve_label = "Straight" if curvature <= 1.08 else ("Gently Curved" if curvature <= 1.22 else "Deeply Curved")
    continuity_label = "Clear & Continuous" if len(valid) == 1 else "Branched / Segmented"

    return {
        "norm_length": norm_length,
        "curvature": curvature,
        "length_label": length_label,
        "curve_label": curve_label,
        "continuity_label": continuity_label,
    }


# --- Model 2 Prediction & Future Forecast Generator ---
def predict_ml_insight(line_name, geom, bundle):
    if bundle is None:
        return None
    query = f"Line {line_name} palm {geom['length_label']} {geom['curve_label']} {geom['continuity_label']}"
    model = bundle["sentiment_model"]
    pred_sent = model.predict([query])[0]
    sent_conf = float(np.max(model.predict_proba([query])[0])) * 100 if hasattr(model, "predict_proba") else 75.0

    # Line-specific rows ko priority dein
    df_ref = bundle["df"]
    q_vec = bundle["retriever_vec"].transform([query])
    sims = cosine_similarity(q_vec, bundle["tfidf_matrix"]).flatten()

    line_mask = df_ref["feature_name"].str.contains(line_name, case=False, na=False).values
    if np.any(line_mask):
        sims_filtered = np.where(line_mask, sims + 0.15, sims)
        best_idx = int(np.argmax(sims_filtered))
    else:
        best_idx = int(np.argmax(sims))

    row = df_ref.iloc[best_idx]
    return {
        "sentiment": pred_sent,
        "sentiment_conf": sent_conf,
        "life_domain": row["life_domain"],
        "interpretation": row["interpretation"],
    }


def build_future_forecast(line_analyses: dict) -> dict:
    """Sabhi detected lines + ML predictions ko mila kar structured Future Forecast banata hai."""
    score = 68

    # Career & Wealth (Head-Line)
    head = line_analyses.get("Head-Line")
    if head:
        g = head["geom"]
        if g["length_label"] == "Long":
            career = "Aane wale 2–3 saalon mein strong analytical career growth, leadership ya technical mastery ke yog hain. Long-term investments aur skill-building aapko financial stability dengi."
            score += 9
        elif g["length_label"] == "Medium":
            career = "Practical decisions se career steady rahega. Job aur side-business/projects ke beech achha balance banega aur consistent income growth dikh rahi hai."
            score += 6
        else:
            career = "Fast execution aur action-oriented roles (business, tech ops, freelancing) mein jaldi success milegi. Bade financial decisions jaldbazi mein lene se bachein."
            score += 3
        if g["curve_label"] == "Deeply Curved":
            career += " Creative ya innovative field mein alag pehchan ban sakti hai."
    else:
        career = "Head-Line clearly detect nahi hui—clear photo upload karne par exact career aur wealth forecast milega."

    # Love & Relationships (Heart-Line)
    heart = line_analyses.get("Heart-Line")
    if heart:
        g = heart["geom"]
        if g["length_label"] == "Long":
            love = "Relationships mein loyalty aur deep emotional bond rahega. Future mein ek supportive aur stable life partner milne ke strong signs hain."
            score += 8
        elif g["length_label"] == "Medium":
            love = "Emotional maturity badhegi; aap dil aur dimaag dono se rishte nibhayenge. Trust build hone par long-lasting partnership banegi."
            score += 5
        else:
            love = "Aap personal space aur independence ko value karte hain. Partner ke saath clear communication rakhne se misunderstandings door rahengi."
            score += 2
        if g["curve_label"] == "Deeply Curved":
            love += " Romantic aur passionate energy aapke personal life ko vibrant banayegi."
    else:
        love = "Heart-Line clearly detect nahi hui—better lighting mein scan karein."

    # Health & Vitality (Life-Line)
    life = line_analyses.get("Life-Line")
    if life:
        g = life["geom"]
        if g["length_label"] == "Long" and g["continuity_label"] == "Clear & Continuous":
            health = "Strong stamina, resilience aur lambi active energy ka yog hai. Mushkil phases se aap aasani se recover kar lenge."
            score += 10
        elif g["length_label"] == "Medium":
            health = "Balanced vitality rahegi. Regular sleep aur fitness routine follow karne se upcoming stressful periods smooth niklenge."
            score += 6
        else:
            health = "Fast-paced lifestyle ki wajah se energy fluctuation ho sakta hai. Diet, rest aur stress management par focus karna future ke liye key rahega."
            score += 3
        if g["curve_label"] == "Deeply Curved":
            health += " Travel aur naye experiences ke kai mauke milenge."
    else:
        health = "Life-Line clearly detect nahi hui—seedhe haath ki photo upload karein."

    # Adjust score from Model 2 ML sentiments
    for info in line_analyses.values():
        ml = info.get("ml")
        if ml:
            if ml["sentiment"] == "Positive":
                score += 2
            elif ml["sentiment"] == "Negative":
                score -= 2

    score = max(45, min(96, score))
    return {"career": career, "love": love, "health": health, "score": score}


def format_line_reading(line_name, geom, ml_info, action):
    if action == "Book ML Prediction" and ml_info:
        return (
            f"**ML Sentiment:** `{ml_info['sentiment']}` ({ml_info['sentiment_conf']:.0f}%) | "
            f"**Domain:** `{ml_info['life_domain']}`  \n"
            f"📖 **Indian Palmistry Insight:** {ml_info['interpretation']}"
        )
    if action == "Actionable Guidance":
        return (
            f"Aapki **{geom['length_label']}** aur **{geom['curve_label']}** {line_name} ke hisaab se "
            f"agale 12 mahino mein consistent routine, clear priorities aur patience se aapko best results milenge."
        )
    return (
        f"Aapki **{geom['length_label']}**, **{geom['curve_label']}** ({geom['continuity_label']}) {line_name} "
        f"steady progress, adaptability aur strong personal potential ko darshati hai."
    )


# --- Init Session State ---
if "nlp_bundle" not in st.session_state:
    st.session_state["nlp_bundle"] = init_nlp_bundle()

# --- Header ---
st.markdown(
    """
    <div class="hero-box">
        <p class="hero-title">🔮 AI Palm Line Reader & Future Forecast</p>
        <p class="hero-sub">
            <b>Dual-Model Pipeline:</b> YOLOv8 (<code>best.pt</code>) haath ki lakeerein scan karta hai aur
            <b>Trained Palmistry ML Model</b> + <b>RL Agent</b> aapke liye personalized future forecast banata hai.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- Sidebar ---
with st.sidebar:
    st.header("⚙️ Detection Settings")
    yolo_path = st.text_input("YOLO model path", value="best.pt")
    conf_thresh = st.slider("Confidence threshold", 0.10, 0.95, 0.25, 0.05)
    mask_alpha = st.slider("Line glow opacity", 0.15, 0.90, 0.55, 0.05)
    selected_lines = st.multiselect(
        "Lines to highlight",
        options=["Head-Line", "Heart-Line", "Life-Line"],
        default=["Head-Line", "Heart-Line", "Life-Line"],
    )
    show_labels = st.toggle("Show labels", value=True)
    show_boxes = st.toggle("Show bounding boxes", value=False)

    st.divider()
    st.header("🧠 Model Status")
    st.success("✅ Model 1: YOLOv8 (`best.pt`)")
    if st.session_state["nlp_bundle"] is not None:
        st.success("✅ Model 2: Palmistry ML Active")
    else:
        st.warning("⚠️ Model 2 not loaded — 'Train CSV Model' tab mein CSV upload karein.")

    st.divider()
    st.header("🎯 RL Agent")
    rl_alpha = st.slider("Learning Rate (α)", 0.05, 0.80, 0.25, 0.05)
    rl_epsilon = st.slider("Exploration Rate (ε)", 0.00, 0.60, 0.20, 0.05)
    agent = PalmistryRLAgent(alpha=rl_alpha, epsilon=rl_epsilon)

    if os.path.exists(FEEDBACK_LOG_FILE):
        fb_df = pd.read_csv(FEEDBACK_LOG_FILE)
        st.metric("Feedbacks Collected", len(fb_df))
        st.metric("Average Reward", f"{fb_df['reward'].mean():+.2f}")

# --- Load YOLO ---
try:
    yolo_model = load_yolo_model(yolo_path)
except Exception as e:
    st.error(f"YOLO model load nahi ho paya (`{yolo_path}`): {e}")
    st.stop()

# --- Main Tabs ---
tab_scan, tab_csv, tab_rl = st.tabs(["🖐️ Scan Hand & Future", "📂 Train CSV Model", "📈 RL Stats"])

with tab_csv:
    st.subheader("📂 Upload CSV Dataset & Train Model 2")
    csv_file = st.file_uploader("Palmistry CSV upload karein (e.g. indian_palmistry_ml_dataset.csv)", type=["csv"])
    if csv_file is not None:
        try:
            df_up = pd.read_csv(csv_file)
            st.write(f"**Rows:** {len(df_up)} | **Columns:** {list(df_up.columns)}")
            st.dataframe(df_up.head(8), use_container_width=True)
            missing = REQUIRED_COLS - set(df_up.columns)
            if missing:
                st.error(f"Missing columns: `{', '.join(missing)}`")
            elif st.button("🚀 Train & Activate Model 2", type="primary", use_container_width=True):
                with st.spinner("ML model train ho raha hai..."):
                    bundle, acc = train_nlp_bundle(df_up)
                    st.session_state["nlp_bundle"] = bundle
                st.success(f"Model 2 ready! Test Accuracy: **{acc * 100:.2f}%**")
                buf_pkl = io.BytesIO()
                joblib.dump(bundle, buf_pkl)
                st.download_button(
                    "⬇️ Download palmistry_nlp_model.pkl",
                    data=buf_pkl.getvalue(),
                    file_name="palmistry_nlp_model.pkl",
                    use_container_width=True,
                )
        except Exception as e:
            st.error(f"CSV Error: {e}")

with tab_rl:
    st.subheader("🧠 Reinforcement Learning Q-Table")
    rows = [
        {"State": s, "Style": a, "Q-Value": v["q"], "Updates": v["n"]}
        for s, acts in agent.q_table.items()
        for a, v in acts.items()
        if v["n"] > 0
    ]
    if rows:
        st.dataframe(pd.DataFrame(rows).sort_values("Q-Value", ascending=False), use_container_width=True)
    else:
        st.info("Scan tab par feedback dene ke baad RL learning stats yahan dikhenge.")

with tab_scan:
    in_mode = st.radio("Input method choose karein:", ["📤 Upload Palm Photo", "📷 Live Camera"], horizontal=True)
    uploaded_img, img_bytes = None, None

    if in_mode == "📤 Upload Palm Photo":
        f = st.file_uploader("Clear palm photo upload karein (JPG, PNG, WEBP)", type=["jpg", "jpeg", "png", "webp"])
        if f is not None:
            img_bytes = f.getvalue()
            uploaded_img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    else:
        cf = st.camera_input("Camera se apni hatheli ki photo click karein")
        if cf is not None:
            img_bytes = cf.getvalue()
            uploaded_img = Image.open(io.BytesIO(img_bytes)).convert("RGB")

    if uploaded_img is not None:
        img_np = np.array(uploaded_img)
        h, w = img_np.shape[:2]
        img_hash = hashlib.md5(img_bytes + str(conf_thresh).encode()).hexdigest()

        if st.session_state.get("last_img_hash") != img_hash:
            st.session_state["last_img_hash"] = img_hash
            st.session_state["chosen_actions"] = {}
            st.session_state["feedback_done"] = {}

        with st.spinner("Model 1 (YOLO) lines read kar raha hai aur Model 2 (ML) forecast bana raha hai..."):
            results = yolo_model.predict(img_np, conf=conf_thresh, verbose=False)
            annotated_img, detections, combined_masks = render_segmentation(
                img_np, results, alpha=mask_alpha, show_boxes=show_boxes, show_labels=show_labels, selected_classes=selected_lines
            )

        c1, c2 = st.columns(2, gap="large")
        with c1:
            st.subheader("Original Hand")
            st.image(uploaded_img, use_container_width=True)
        with c2:
            st.subheader("AI Scanned Lines")
            st.image(annotated_img, use_container_width=True)
            buf = io.BytesIO()
            Image.fromarray(annotated_img).save(buf, format="PNG")
            st.download_button(
                "⬇️ Download Scanned Hand (PNG)",
                data=buf.getvalue(),
                file_name="scanned_palm.png",
                mime="image/png",
                use_container_width=True,
            )

        st.divider()

        if not detections:
            st.warning("Koi palm line detect nahi hui. Achhi lighting mein photo lein ya sidebar se confidence threshold kam karein.")
        else:
            best_per_line = {}
            for d in detections:
                if d["name"] not in best_per_line or d["conf"] > best_per_line[d["name"]]:
                    best_per_line[d["name"]] = d["conf"]

            nlp_bundle = st.session_state["nlp_bundle"]
            line_analyses = {}
            for lname in ["Head-Line", "Heart-Line", "Life-Line"]:
                if lname in best_per_line and lname in combined_masks:
                    geom = analyze_line_geometry(combined_masks[lname], (h, w))
                    ml_info = predict_ml_insight(lname, geom, nlp_bundle)
                    line_analyses[lname] = {"conf": best_per_line[lname], "geom": geom, "ml": ml_info}

            # --- Section 1: Future Forecast Summary ---
            forecast = build_future_forecast(line_analyses)
            st.subheader("🔮 Your Palmistry & Future Forecast")

            m1, m2, m3 = st.columns(3)
            m1.metric("Destiny Energy Score", f"{forecast['score']} / 100")
            m2.metric("Major Lines Scanned", f"{len(line_analyses)} / 3")
            avg_conf = np.mean(list(best_per_line.values())) * 100
            m3.metric("Vision AI Confidence", f"{avg_conf:.1f}%")

            f1, f2, f3 = st.columns(3)
            with f1:
                st.markdown(
                    f"""<div class="forecast-card">
                    <h4>💼 Career & Wealth Future</h4>
                    <p style="color:#d1d5db; font-size:0.93rem;">{forecast['career']}</p>
                    </div>""",
                    unsafe_allow_html=True,
                )
            with f2:
                st.markdown(
                    f"""<div class="forecast-card">
                    <h4>❤️ Love & Marriage Future</h4>
                    <p style="color:#d1d5db; font-size:0.93rem;">{forecast['love']}</p>
                    </div>""",
                    unsafe_allow_html=True,
                )
            with f3:
                st.markdown(
                    f"""<div class="forecast-card">
                    <h4>🌿 Health & Vitality Future</h4>
                    <p style="color:#d1d5db; font-size:0.93rem;">{forecast['health']}</p>
                    </div>""",
                    unsafe_allow_html=True,
                )

            st.divider()
            st.subheader("📜 Line-by-Line Dual-Model Breakdown (Rate to Train RL)")

            for lname in ["Head-Line", "Heart-Line", "Life-Line"]:
                meta = LINE_META[lname]
                if lname in line_analyses:
                    info = line_analyses[lname]
                    geom = info["geom"]
                    ml_info = info["ml"]
                    state_key = f"{lname} | {geom['length_label']} | {geom['curve_label']}"

                    if lname not in st.session_state["chosen_actions"]:
                        st.session_state["chosen_actions"][lname] = agent.select_action(state_key)
                    chosen_action, rl_mode = st.session_state["chosen_actions"][lname]

                    reading_md = format_line_reading(lname, geom, ml_info, chosen_action)

                    st.markdown(
                        f"""
                        <div class="line-card" style="border-left: 4px solid {meta['hex']};">
                            <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:0.5rem;">
                                <strong style="font-size:1.08rem;">{meta['title']}</strong>
                                <span class="badge" style="background:{meta['hex']}25; color:{meta['hex']};">
                                    YOLO {info['conf']*100:.1f}%
                                </span>
                            </div>
                            <div>
                                <span class="pill">📏 Length: <b>{geom['length_label']}</b></span>
                                <span class="pill">〰️ Shape: <b>{geom['curve_label']}</b></span>
                                <span class="pill">✨ Pattern: <b>{geom['continuity_label']}</b></span>
                                <span class="pill">🤖 Style: <b>{chosen_action}</b> ({rl_mode})</span>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    st.markdown(reading_md)

                    if st.session_state["feedback_done"].get(lname):
                        st.success(st.session_state["feedback_done"][lname])
                    else:
                        b1, b2, b3, b4 = st.columns([1, 1, 1, 2])
                        comment = b4.text_input(
                            "Feedback",
                            key=f"c_{img_hash}_{lname}",
                            placeholder="Optional comment...",
                            label_visibility="collapsed",
                        )
                        if b1.button("👍 Accurate", key=f"p_{img_hash}_{lname}", use_container_width=True):
                            q = agent.update(state_key, chosen_action, +1.0)
                            log_feedback(state_key, lname, chosen_action, +1.0, "Accurate", comment)
                            st.session_state["feedback_done"][lname] = f"Thanks! RL Reward +1.0 → Q={q:.3f}"
                            st.rerun()
                        if b2.button("😐 Partial", key=f"m_{img_hash}_{lname}", use_container_width=True):
                            q = agent.update(state_key, chosen_action, +0.2)
                            log_feedback(state_key, lname, chosen_action, +0.2, "Partial", comment)
                            st.session_state["feedback_done"][lname] = f"Saved! RL Reward +0.2 → Q={q:.3f}"
                            st.rerun()
                        if b3.button("👎 Inaccurate", key=f"n_{img_hash}_{lname}", use_container_width=True):
                            q = agent.update(state_key, chosen_action, -1.0)
                            log_feedback(state_key, lname, chosen_action, -1.0, "Inaccurate", comment)
                            st.session_state["feedback_done"][lname] = f"Updated! RL Penalty -1.0 → Q={q:.3f}"
                            st.rerun()
                else:
                    st.info(f"{meta['title']} is photo mein clearly detect nahi hui.")

            st.caption(
                "⚠️ Disclaimer: Yeh future forecast traditional Indian palmistry rules aur AI pattern analysis par based hai — sirf entertainment aur self-reflection ke liye."
            )
    else:
        st.info("Apni hatheli ki clear photo upload karein ya camera use karein taaki dono models milkar reading aur future forecast bana sakein.")