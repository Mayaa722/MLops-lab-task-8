from typing import Annotated, List, TypedDict
from langgraph.graph.message import add_messages


# The "backpack" shared by every agent in the swarm.
class AgentState(TypedDict):
    messages: Annotated[List, add_messages]  # full conversation history (appended by the reducer)
    research_notes: str   # written by the Researcher
    draft: str            # written by the Writer
    review_status: str    # "approved" or "rejected" (written by the Reviewer)
    feedback: str         # Reviewer comments sent back to the Writer
    revision: int         # how many drafts the Writer has produced
    next_step: str        # decided by the Supervisor
