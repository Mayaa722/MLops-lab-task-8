import sys
from langchain_core.messages import HumanMessage
from graph import build_graph

# Compile with Checkpointer + Human-in-the-Loop interrupt before the Reviewer
graph = build_graph(human_in_the_loop=True)

if __name__ == "__main__":
    print("--- Research & Writing Swarm (Researcher -> Writer -> Reviewer Loop) ---")
    config = {"configurable": {"thread_id": "writing_run_1"}}

    user_input = sys.argv[1] if len(sys.argv) > 1 else input("Topic: ")
    print(f"Topic: {user_input}")
    current_input = {"messages": [HumanMessage(content=user_input)], "revision": 0}

    final_state = None
    while True:
        try:
            for s in graph.stream(current_input, config=config, stream_mode="updates"):  # type: ignore
                for node, update in s.items():
                    if node == "Supervisor":
                        print(f"\n\033[95m[Supervisor]: next -> {update['next_step']}\033[0m")
                    elif node == "Researcher":
                        print(f"\n\033[96m[Researcher Notes]:\033[0m\n{update['research_notes']}")
                    elif node == "Writer":
                        print(f"\n\033[94m[Writer Draft #{update['revision']}]:\033[0m\n{update['draft']}")
                    elif node == "Reviewer":
                        color = "\033[92m" if update["review_status"] == "approved" else "\033[91m"
                        print(f"\n{color}[Reviewer]: {update['messages'][-1].content}\033[0m")
        except Exception as e:
            print(f"Error: {e}")
            break

        # Handle Interrupt (Human-in-the-Loop)
        snapshot = graph.get_state(config)  # type: ignore
        if snapshot.next:
            print(f"\n--- Paused before {snapshot.next} ---")
            approve = input("Proceed with review? (yes/no): ").strip()
            print(approve)
            if approve.lower() == "yes":
                current_input = None  # resume from the checkpoint
            else:
                break
        else:
            final_state = snapshot.values
            print("\n--- Task Complete ---")
            print(f"Final status: {final_state.get('review_status')} after {final_state.get('revision')} draft(s)")
            # Show checkpoint history (persistence / time travel)
            history = list(graph.get_state_history(config))  # type: ignore
            print(f"Checkpoints saved for thread '{config['configurable']['thread_id']}': {len(history)}")
            if final_state.get("draft"):
                with open("article.md", "w", encoding="utf-8") as f:
                    f.write(final_state["draft"])
                print("\033[92m[System]: Final article saved to 'article.md'\033[0m")
            break
