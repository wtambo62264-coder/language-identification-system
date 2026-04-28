import streamlit as st
from language_predictor import LanguagePredictor

st.set_page_config(
    page_title="Language Identifier",
    page_icon="🌐",
    layout="centered"
)

st.title("🌐 Language Identification System")
st.write("Enter a short message and the system will predict the language. It can also detect **code-mixed** text (top 2 languages).")

# Fixed (simple) code-mix settings
WINDOW_WORDS = 5
STEP_WORDS = 3
SECOND_MIN_SHARE = 0.25


@st.cache_resource
def load_predictor():
    predictor = LanguagePredictor(
        model_name="Best Model (from Phase 5)",
        model_filename="best_model.pkl",
        vectorizer_filename="tfidf_vectorizer.pkl"
    )
    ok = predictor.setup()
    if not ok:
        return None
    return predictor


predictor = load_predictor()

if predictor is None:
    st.error("Failed to load model/vectorizer. Please check that the files exist:\n"
             "- trained_models/best_model.pkl\n"
             "- extracted_features/tfidf_vectorizer.pkl")
    st.stop()

text = st.text_area(
    "Enter text:",
    height=140,
    placeholder="Example: Hello habari gani bro..."
)

if st.button("Predict"):
    if not text.strip():
        st.warning("Please enter some text.")
        st.stop()

    # 1) Normal single prediction
    single = predictor.predict(text)
    if single is None:
        st.error("Prediction failed.")
        st.stop()

    st.subheader("Result (Single Prediction)")
    st.write(f"**Predicted language:** {single['language']}")
    if single.get("confidence") is not None:
        st.write(f"**Confidence:** {single['confidence']*100:.2f}%")

    # 2) Code-mixed (Top 2 languages)
    mix = predictor.predict_code_mixed_top2(
        text,
        window_words=WINDOW_WORDS,
        step_words=STEP_WORDS,
        second_min_share=SECOND_MIN_SHARE
    )

    st.subheader("Code-mixed Check (Top 2)")
    if mix["top1_language"] is None:
        st.write("Not enough text to analyze.")
    else:
        top1 = mix["top1_language"]
        top2 = mix["top2_language"]
        s1 = mix["top1_share"] * 100
        s2 = mix["top2_share"] * 100

        if mix["is_code_mixed"] and top2 is not None:
            st.success(f"Code-mixed: **{top1} + {top2}**")
            st.write(f"Top 1: {top1} ({s1:.1f}%)")
            st.write(f"Top 2: {top2} ({s2:.1f}%)")
        else:
            st.info(f"Looks mostly like **{top1}**")
            st.write(f"Top 1: {top1} ({s1:.1f}%)")
            if top2 is not None:
                st.write(f"Top 2: {top2} ({s2:.1f}%)")