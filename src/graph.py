from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from state import AgentState
from nodes import supervisor_node, researcher_node, writer_node, reviewer_node


def build_graph(human_in_the_loop: bool = False, checkpointer=None):
    # 1. Initialize Graph
    workflow = StateGraph(AgentState)

    # 2. Add Nodes (one per agent)
    workflow.add_node("Supervisor", supervisor_node)
    workflow.add_node("Researcher", researcher_node)
    workflow.add_node("Writer", writer_node)
    workflow.add_node("Reviewer", reviewer_node)

    # 3. Every specialist reports back to the Supervisor
    workflow.add_edge(START, "Supervisor")
    workflow.add_edge("Researcher", "Supervisor")
    workflow.add_edge("Writer", "Supervisor")
    workflow.add_edge("Reviewer", "Supervisor")

    # 4. Conditional Edge: the Supervisor's decision point (creates the Writer <-> Reviewer loop)
    workflow.add_conditional_edges(
        "Supervisor",
        lambda state: state["next_step"],
        {
            "Researcher": "Researcher",
            "Writer": "Writer",
            "Reviewer": "Reviewer",
            "FINISH": END,
        },
    )

    # 5. Compile with a Checkpointer (memory / persistence) and optional interrupt
    return workflow.compile(
        checkpointer=checkpointer or MemorySaver(),
        interrupt_before=["Reviewer"] if human_in_the_loop else None,
    )


if __name__ == "__main__":
    # Save the architecture diagram
    graph = build_graph()
    png = graph.get_graph().draw_mermaid_png()
    with open("agent_graph.png", "wb") as f:
        f.write(png)
    with open("agent_graph.mmd", "w") as f:
        f.write(graph.get_graph().draw_mermaid())
    print("Saved agent_graph.png and agent_graph.mmd")
