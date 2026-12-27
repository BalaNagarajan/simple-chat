"""Streamlit chat UI for the movie bot."""

import streamlit as st

import ollama_client
import reliable_client
from input_guardrails import run_input_guardrails
from output_guardrails import run_output_guardrails

st.title("🎬 Movie Chat")

# Before/after switches for the article demo
st.sidebar.header("Harness")
reliability_on = st.sidebar.toggle("🛡️ Reliability", value=True)
st.sidebar.caption("Timeouts, retries, output-token cap, friendly errors")
input_guard_on = st.sidebar.toggle("🚧 Input guardrails", value=True)
st.sidebar.caption("Empty, length, injection, PII, harmful, topic checks")
output_guard_on = st.sidebar.toggle("🔍 Output guardrails", value=True)
st.sidebar.caption("Empty, prompt leak, PII masking, safety model, topic judge")

# Keep the chat on screen across Streamlit reruns
if "messages" not in st.session_state:
    st.session_state.messages = []

# Clear button: wipe the chat history and redraw the page
if st.button("🗑️ Clear chat"):
    st.session_state.messages = []
    st.rerun()

# Show previous messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

# Input box at the bottom
if question := st.chat_input("Ask me anything about movies..."):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):
        answer, blocked, error = None, None, None

        # 1. Check input -> call model -> check output, while the spinner is shown
        with st.spinner("Thinking..."):
            try:
                if input_guard_on:
                    result = run_input_guardrails(question)
                    if not result.allowed:
                        blocked = result.user_message  # model is never called

                if not blocked:
                    if reliability_on:
                        reply = reliable_client.ask_movie_bot(question)
                        answer, done_reason = reply.text, reply.done_reason
                    else:
                        answer, done_reason = ollama_client.ask_movie_bot(question), ""  # POC

                    if output_guard_on:
                        checked = run_output_guardrails(question, answer, done_reason)
                        if checked.allowed:
                            answer = checked.text  # may be masked / annotated
                        else:
                            blocked = checked.text  # safe fallback message
            except reliable_client.MovieBotError as e:
                error = str(e)

        # 2. Spinner is gone, now show the result
        if blocked:
            st.warning(blocked)  # guardrail refusal; turn isn't saved
        elif error:
            st.error(error)  # service problem; turn isn't saved
        else:
            st.write(answer)
            st.session_state.messages.append({"role": "assistant", "content": answer})
