import streamlit as st

from src.chatbot import answer_question

st.set_page_config(page_title="College FAQ Chatbot", page_icon="🎓")

st.title("🎓 College FAQ Chatbot")
st.caption(
    "A RAG chatbot that answers only from the supplied dataset "
    "(Sunrise Institute of Technology FAQ)."
)

REASONS = {
    "below_threshold": "No record in the dataset is similar enough to this question.",
    "not_answerable": "Related records were found, but none states the answer.",
    "llm_declined": "The model could not find the answer in the retrieved records.",
}

if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.header("About")
    st.write(
        "Answers come only from the dataset in data/college_faq.csv. "
        "If the answer is not there, the bot says so instead of guessing."
    )
    show_sources = st.checkbox("Show source records", value=True)
    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()
    st.subheader("Try asking")
    st.markdown(
        "- What courses are available?\n"
        "- Which programs can students study?\n"
        "- Does the institution help students find jobs?\n"
        "- What is the eligibility for MBA?\n"
        "- What is the hostel fee?\n"
        "- What is the weather today?"
    )


def render_sources(sources: list[dict]) -> None:
    with st.expander(f"Sources ({len(sources)})"):
        for s in sources:
            st.markdown(
                f"**Row {s['source_row']}** · {s['category']} · similarity {s['score']:.2f}"
            )
            st.markdown(f"Q: {s['question']}")
            st.markdown(f"A: {s['answer']}")
            st.divider()


# Show the conversation so far
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            if show_sources and msg.get("sources"):
                render_sources(msg["sources"])
            elif msg.get("reason"):
                st.caption(REASONS.get(msg["reason"], ""))

question = st.chat_input("Ask a question about the college...")

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching the dataset..."):
                result = answer_question(question)
        except Exception as e:
            st.error(f"Something went wrong while answering: {e}")
        else:
            st.markdown(result["answer"])
            if show_sources and result["sources"]:
                render_sources(result["sources"])
            elif result["reason"]:
                st.caption(REASONS.get(result["reason"], ""))
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": result["answer"],
                    "sources": result["sources"],
                    "reason": result["reason"],
                }
            )