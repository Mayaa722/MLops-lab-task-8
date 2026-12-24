from langchain_ollama import ChatOllama
from langchain_core.messages import AIMessage, SystemMessage, HumanMessage

MAX_REVISIONS = 3  # safety limit so the Writer <-> Reviewer loop always ends

# Different, specialised settings for each role
llm_researcher = ChatOllama(model="qwen3:4b-instruct", temperature=0)    # factual, deterministic
llm_writer = ChatOllama(model="qwen3:4b-instruct", temperature=0.7)      # creative writing
llm_reviewer = ChatOllama(model="qwen3:4b-instruct", temperature=0)      # strict critique


def supervisor_node(state):
    """Router: reads the state and decides which specialist works next."""
    last_message = state["messages"][-1]
    name = getattr(last_message, "name", None)

    # 1. New user request -> Researcher gathers facts first
    if not name:
        return {"next_step": "Researcher"}

    # 2. Research done -> Writer drafts the article
    if name == "Researcher":
        return {"next_step": "Writer"}

    # 3. Draft done -> Reviewer checks it
    if name == "Writer":
        return {"next_step": "Reviewer"}

    # 4. Review done -> finish if approved, otherwise loop back to Writer
    if name == "Reviewer":
        if state.get("review_status") == "approved":
            return {"next_step": "FINISH"}
        if state.get("revision", 0) >= MAX_REVISIONS:
            return {"next_step": "FINISH"}
        return {"next_step": "Writer"}

    return {"next_step": "FINISH"}


def researcher_node(state):
    """Collects key facts about the topic as bullet points."""
    topic = state["messages"][0].content
    prompt = f"""You are a Research Analyst.
    TOPIC: {topic}
    TASK: List 5 to 7 accurate, concise key facts about this topic as bullet points.
    OUTPUT RULE: Output ONLY the bullet points. No introduction, no conclusion."""

    response = llm_researcher.invoke([SystemMessage(content=prompt)])
    notes = response.content.strip()

    return {
        "messages": [AIMessage(content=notes, name="Researcher")],
        "research_notes": notes,
    }


def writer_node(state):
    """Writes (or rewrites) a short article using the research notes."""
    topic = state["messages"][0].content
    notes = state.get("research_notes", "")
    feedback = state.get("feedback", "")
    revision = state.get("revision", 0) + 1

    if feedback and state.get("review_status") == "rejected":
        prompt = f"""You are a Technical Writer.
        TOPIC: {topic}
        RESEARCH NOTES:
        {notes}

        YOUR PREVIOUS DRAFT:
        {state.get("draft", "")}

        The Reviewer REJECTED it with this feedback:
        "{feedback}"

        TASK: Rewrite the article to fix every point in the feedback.
        RULES: A title line, then 2 short paragraphs (max 180 words total). Use only the research notes.
        Output ONLY the article."""
    else:
        prompt = f"""You are a Technical Writer.
        TOPIC: {topic}
        RESEARCH NOTES:
        {notes}

        TASK: Write a short article for beginners based ONLY on the research notes.
        RULES: A title line, then 2 short paragraphs (max 180 words total).
        Output ONLY the article."""

    response = llm_writer.invoke([SystemMessage(content=prompt)])
    draft = response.content.strip()

    return {
        "messages": [AIMessage(content=draft, name="Writer")],
        "draft": draft,
        "revision": revision,
    }


def reviewer_node(state):
    """Checks the draft against the research notes and the rules."""
    topic = state["messages"][0].content
    draft = state.get("draft", "")
    notes = state.get("research_notes", "")
    word_count = len(draft.split())

    # 1. Hard rule check (no LLM needed)
    if word_count > 220:
        review = f"The article is too long ({word_count} words). Cut it to under 180 words."
        status = "rejected"
    else:
        # 2. Ask the critique model to judge quality and accuracy
        prompt = f"""You are a strict Editor.
        TOPIC: {topic}
        RESEARCH NOTES:
        {notes}

        ARTICLE:
        {draft}

        Check: (1) it has a title, (2) it is accurate according to the notes,
        (3) it is clear for beginners, (4) it stays on the topic.
        If ALL checks pass reply with the single word 'APPROVED'.
        Otherwise reply 'REJECTED:' followed by short, specific fixes."""

        response = llm_reviewer.invoke([SystemMessage(content=prompt)])
        text = response.content.strip()
        if text.upper().startswith("APPROVED"):
            review = "Article is accurate, clear and follows the rules."
            status = "approved"
        else:
            review = text.replace("REJECTED:", "").strip()
            status = "rejected"

    return {
        "messages": [
            AIMessage(content=f"Status: {status.upper()}. {review}", name="Reviewer")
        ],
        "review_status": status,
        "feedback": review,
    }
