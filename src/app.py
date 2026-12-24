import uuid
import streamlit as st
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import MemorySaver
from graph import build_graph

st.set_page_config(page_title="Research & Writing Swarm", page_icon="🤖", layout="wide")


# One checkpointer for the whole web session -> memory persists across runs (per thread_id)
@st.cache_resource
def get_graph():
    return build_graph(checkpointer=MemorySaver())


graph = get_graph()

st.title("🤖 Research & Writing Swarm")
st.caption("LangGraph multi-agent system: Supervisor → Researcher → Writer ⇄ Reviewer (Ollama qwen3:4b-instruct)")

with st.sidebar:
    st.header("Architecture")
    st.image("agent_graph.png")
    if "thread_id" not in st.session_state:
        st.session_state.thread_id = f"web_{uuid.uuid4().hex[:6]}"
    st.text_input("Checkpointer thread_id", key="thread_id")

topic = st.text_input("Topic", value="How solar panels generate electricity")
run = st.button("Run Swarm", type="primary")

if run and topic:
    config = {"configurable": {"thread_id": st.session_state.thread_id}}
    inputs = {"messages": [HumanMessage(content=topic)], "revision": 0,
              "feedback": "", "review_status": "", "draft": ""}
    final = None
    with st.status("Agents collaborating...", expanded=True) as status:
        for s in graph.stream(inputs, config=config, stream_mode="updates"):
            for node, update in s.items():
                if node == "Supervisor":
                    st.markdown(f"🧭 **Supervisor** → next: `{update['next_step']}`")
                elif node == "Researcher":
                    with st.chat_message("assistant", avatar="🔎"):
                        st.markdown("**Researcher notes**")
                        st.markdown(update["research_notes"])
                elif node == "Writer":
                    with st.chat_message("assistant", avatar="✍️"):
                        st.markdown(f"**Writer — draft #{update['revision']}**")
                        st.markdown(update["draft"])
                elif node == "Reviewer":
                    ok = update["review_status"] == "approved"
                    with st.chat_message("assistant", avatar="✅" if ok else "❌"):
                        st.markdown(f"**Reviewer:** {update['messages'][-1].content}")
        final = graph.get_state(config).values
        status.update(label="Task complete", state="complete", expanded=True)

    history = list(graph.get_state_history(config))
    c1, c2, c3 = st.columns(3)
    c1.metric("Final status", final.get("review_status", "-").upper())
    c2.metric("Drafts written", final.get("revision", 0))
    c3.metric("Checkpoints saved", len(history))
    st.subheader("📄 Final article")
    st.markdown(final.get("draft", ""))
