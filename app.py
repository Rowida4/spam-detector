import streamlit as st

from model.predict import inference, top_spam_words

st.set_page_config(page_title="Spam Detector", page_icon="📧")
st.title("📧 Spam Message Detector")
st.write("Paste an email/SMS text and the model will tell you if it is **spam** or **ham**.")

EXAMPLES = {
    "— choose an example —": "",
    "Spam example": "WINNER!! You have been selected to receive a £900 prize reward! Call 09061701461 now to claim.",
    "Ham example": "Hey, are we still meeting for lunch tomorrow at 1? Let me know.",
}
choice = st.selectbox("Try an example", list(EXAMPLES))
text = st.text_area("Message text", value=EXAMPLES[choice], height=160)

if st.button("Check message", type="primary"):
    if not text.strip():
        st.warning("Please enter some text first.")
    else:
        res = inference(text)
        if res["label"] == "spam":
            st.error(f"🚨 SPAM — confidence {res['confidence']:.1%}")
        else:
            st.success(f"✅ HAM (not spam) — confidence {res['confidence']:.1%}")
        st.progress(res["spam_probability"], text=f"Spam probability: {res['spam_probability']:.1%}")

        words = [w for w, s in top_spam_words(text) if s > 0]
        if words:
            st.caption("Words that pushed the score toward spam: " + ", ".join(f"`{w}`" for w in words))
