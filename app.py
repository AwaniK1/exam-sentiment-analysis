import streamlit as st
import pandas as pd
import numpy as np
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from nrclex import NRCLex
import plotly.express as px


# ----------------------------
# Sentiment Helpers
# ----------------------------
analyzer = SentimentIntensityAnalyzer()


def label_from_vader_score(score: float) -> str:
    if score >= 0.05:
        return "Positive"
    elif score <= -0.05:
        return "Negative"
    else:
        return "Neutral"


def analyze_sentiment_df(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["text"] = df["text"].fillna("").astype(str).str.strip()
    df = df[df["text"] != ""]
    if df.empty:
        return pd.DataFrame(columns=["text", "compound", "label"])
    df["compound"] = df["text"].apply(lambda t: analyzer.polarity_scores(t)["compound"])
    df["label"] = df["compound"].apply(label_from_vader_score)
    return df


# ----------------------------
# Emotion Analysis
# ----------------------------
EMOTIONS = ["fear", "joy", "sadness", "positive", "negative"]


def summarize_emotions(df: pd.DataFrame) -> pd.Series:
    counts = {e: 0 for e in EMOTIONS}
    for text in df["text"].fillna(""):
        if not text.strip():
            continue
        emo = NRCLex(text)
        raw = emo.raw_emotion_scores
        for e in EMOTIONS:
            counts[e] += raw.get(e, 0)
    s = pd.Series(counts, dtype=float)
    total = s.sum()
    if total > 0:
        s = (s / total) * 100.0
    return s


# ----------------------------
# Distribution Utilities
# ----------------------------
def distribution_counts(df_labeled: pd.DataFrame) -> pd.Series:
    if df_labeled.empty:
        return pd.Series({"Positive": 0, "Neutral": 0, "Negative": 0})
    return df_labeled["label"].value_counts().reindex(["Positive", "Neutral", "Negative"], fill_value=0)


def distribution_percentages(df_labeled: pd.DataFrame) -> pd.Series:
    counts = distribution_counts(df_labeled)
    total = counts.sum()
    if total == 0:
        return counts
    return (counts / total) * 100.0


def text_area_to_df(text_blob: str) -> pd.DataFrame:
    lines = [l.strip() for l in (text_blob or "").split("\n")]
    lines = [l for l in lines if l]
    return pd.DataFrame({"text": lines}) if lines else pd.DataFrame(columns=["text"])


# ----------------------------
# NEW: Smart CSV Column Detection
# ----------------------------
def process_csv_file(file):
    df = pd.read_csv(file)
    df.columns = df.columns.str.strip().str.lower()

    # If single column 'text', just use that
    if 'text' in df.columns and len(df.columns) == 1:
        return df[['text']].copy()

    # Helper: function to check if first col looks like datetime
    def is_datetime_series(s):
        try:
            pd.to_datetime(s.dropna().iloc[:5])
            return True
        except Exception:
            return False

    # Check if first column is datetime-like
    first_col = df.columns[0]
    if is_datetime_series(df[first_col]):
        # skip first col and combine rest
        feedback_cols = df.columns[1:]
    else:
        feedback_cols = df.columns

    # Combine all feedback columns into one 'text' column per row
    df['text'] = df[feedback_cols].astype(str).apply(lambda row: ' '.join(row.values).strip(), axis=1)

    # Remove empty rows if any
    df = df[df['text'].str.strip() != '']

    return df[['text']]



# ----------------------------
# Streamlit App UI
# ----------------------------
st.set_page_config(page_title="Exam Sentiment Shift", page_icon="📊", layout="wide")
st.title("📊 Sentiment Analysis of Student Feedback: Before vs After Exam")
st.write("Upload CSVs (from Google Forms, etc.) or paste comments. We'll classify sentiment and emotions, compare **Before** vs **After**, and show the shift.")


with st.sidebar:
    st.header("Input Options")
    mode = st.radio("How will you provide data?", ["Upload CSVs", "Paste text"])
    st.caption("CSV must have one column of text responses (e.g., Google Form feedback).")


# ----------------------------
# Input Sections
# ----------------------------
col1, col2 = st.columns(2)


with col1:
    st.subheader("Before Exam")
    if mode == "Upload CSVs":
        file_before = st.file_uploader("Upload before_exam.csv", type=["csv"], key="before")
        if file_before is not None:
            df_before = process_csv_file(file_before)
        else:
            st.info("No file uploaded. Using sample data.")
            df_before = pd.DataFrame({"text": [
                "I am very nervous about the exam and not sure I will pass",
                "I studied a lot but still feel anxious",
                "Feeling stressed, there is too much to revise",
                "I think the paper will be tough",
                "I am confident about some topics but overall scared",
            ]})
    else:
        txt_before = st.text_area("Paste comments (one per line, Before Exam)", height=200)
        df_before = text_area_to_df(txt_before)


with col2:
    st.subheader("After Exam")
    if mode == "Upload CSVs":
        file_after = st.file_uploader("Upload after_exam.csv", type=["csv"], key="after")
        if file_after is not None:
            df_after = process_csv_file(file_after)
        else:
            st.info("No file uploaded. Using sample data.")
            df_after = pd.DataFrame({"text": [
                "The exam was easier than I expected and I feel relieved",
                "I am happy with how I attempted the questions",
                "It was confusing in parts and I am worried about my score",
                "I think I did okay overall",
                "I am still anxious about the results but feel a bit better now",
            ]})
    else:
        txt_after = st.text_area("Paste comments (one per line, After Exam)", height=200)
        df_after = text_area_to_df(txt_after)


# ----------------------------
# Run Analysis
# ----------------------------
run = st.button("🔍 Run Analysis")


if run:
    if df_before.empty or df_after.empty:
        st.error("Please provide at least one comment in each set.")
        st.stop()


    with st.spinner("Analyzing sentiments…"):
        dfb = analyze_sentiment_df(df_before)
        dfa = analyze_sentiment_df(df_after)


    with st.spinner("Summarizing emotions…"):
        emo_before = summarize_emotions(dfb)
        emo_after = summarize_emotions(dfa)


    # ----------------------------
    # KPIs
    # ----------------------------
    st.subheader("Overall Sentiment Summary")
    b_pct = distribution_percentages(dfb).round(1)
    a_pct = distribution_percentages(dfa).round(1)


    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Before: Positive %", f"{b_pct['Positive']:.1f}")
    k2.metric("Before: Negative %", f"{b_pct['Negative']:.1f}")
    k3.metric("After: Positive %", f"{a_pct['Positive']:.1f}", f"{(a_pct['Positive'] - b_pct['Positive']):+.1f} Δ")
    k4.metric("After: Negative %", f"{a_pct['Negative']:.1f}", f"{(a_pct['Negative'] - b_pct['Negative']):+.1f} Δ")


    # ----------------------------
    # Sentiment Distribution Chart
    # ----------------------------
    st.subheader("Sentiment Distribution (Before vs After)")
    dist_df = pd.DataFrame({
        "Sentiment": ["Positive", "Neutral", "Negative"] * 2,
        "Percentage": list(b_pct.values) + list(a_pct.values),
        "Phase": ["Before"] * 3 + ["After"] * 3
    })
    fig = px.bar(dist_df, x="Sentiment", y="Percentage", color="Phase", barmode="group", text="Percentage")
    fig.update_traces(texttemplate='%{text:.1f}%', textposition='outside')
    fig.update_layout(yaxis_title="% of comments", xaxis_title="")
    st.plotly_chart(fig, use_container_width=True)


    # ----------------------------
    # Emotion Distribution Chart
    # ----------------------------
    st.subheader("Emotion Distribution (Key 5)")
    emo_df = pd.DataFrame({
        "Emotion": EMOTIONS,
        "Before %": emo_before.reindex(EMOTIONS, fill_value=0).values,
        "After %": emo_after.reindex(EMOTIONS, fill_value=0).values
    })
    emo_long = emo_df.melt(id_vars="Emotion", var_name="Phase", value_name="Percentage")
    fig2 = px.bar(emo_long, x="Emotion", y="Percentage", color="Phase", barmode="group", text="Percentage")
    fig2.update_traces(texttemplate='%{text:.1f}%', textposition='outside')
    fig2.update_layout(yaxis_title="% of emotion tokens", xaxis_title="")
    st.plotly_chart(fig2, use_container_width=True)


    # ----------------------------
    # Interpretation
    # ----------------------------
    st.subheader("Automated Interpretation & Recommendations")
    neg_shift = a_pct["Negative"] - b_pct["Negative"]
    pos_shift = a_pct["Positive"] - b_pct["Positive"]


    bullets = []
    if neg_shift >= 8:
        bullets.append("Negative sentiment increased notably after the exam → **evidence of exam-induced stress or dissatisfaction**.")
    if pos_shift >= 8:
        bullets.append("Positive sentiment increased after the exam → **evidence of relief/confidence post-exam**.")
    if emo_after.get("fear", 0) > emo_before.get("fear", 0):
        bullets.append("**Fear** increased post-exam → consider anxiety-reducing debriefs.")
    if emo_after.get("joy", 0) > emo_before.get("joy", 0):
        bullets.append("**Joy** increased → parts of the assessment may be well-aligned with preparation.")
    if not bullets:
        bullets.append("No major shifts detected. Consider larger sample size for stronger conclusions.")


    for b in bullets:
        st.markdown(f"- {b}")


    st.info("Use this section in your report: tie observed shifts to academic interventions (e.g., better prep sessions, post-exam reflection).")


    # ----------------------------
    # Downloads
    # ----------------------------
    st.subheader("Download Labeled Data")
    dfb_out = dfb.copy()
    dfb_out["phase"] = "before"
    dfa_out = dfa.copy()
    dfa_out["phase"] = "after"
    out = pd.concat([dfb_out, dfa_out], ignore_index=True)
    csv = out.to_csv(index=False).encode("utf-8")
    st.download_button("⬇️ Download labeled results (CSV)", csv, file_name="sentiment_labeled.csv", mime="text/csv")


    with st.expander("See labeled rows"):
        st.write(out.head(50))
else:
    st.info("Provide inputs and click **Run Analysis** to see results.")



