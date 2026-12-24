# MLOps Lab 8 – Research & Writing Specialist Swarm (LangGraph)

A multi-agent system built with **LangGraph** and local **Ollama** models.
A **Supervisor** routes a topic through three specialised agents that collaborate to
produce a short, reviewed article.

## Agents

| Role | Model | Job |
|------|-------|-----|
| Supervisor | rule-based router | Reads the state and decides the `next_step` |
| Researcher | `qwen3:4b-instruct` (temp 0) | Collects 5–7 key facts about the topic |
| Writer | `qwen3:4b-instruct` (temp 0.7) | Writes / rewrites the article from the notes |
| Reviewer | `qwen3:4b-instruct` (temp 0) | Checks length, accuracy, clarity → `approved` / `rejected` |

## Assignment requirements

1. **Team** – Researcher, Writer and Reviewer (3 specialised agents) – [src/nodes.py](src/nodes.py)
2. **Coordination** – `Supervisor` router node – [src/nodes.py](src/nodes.py)
3. **State / Memory** – `AgentState` + `MemorySaver` checkpointer with a `thread_id` (plus checkpoint history) – [src/state.py](src/state.py), [src/graph.py](src/graph.py)
4. **Logic** – conditional edge from the Supervisor; a rejected review loops back to the Writer (max 3 drafts) – [src/graph.py](src/graph.py)
5. **Human-in-the-loop** – CLI pauses with `interrupt_before=["Reviewer"]` – [src/agent.py](src/agent.py)

## Architecture

![Agent graph](src/agent_graph.png)

```
User topic -> Supervisor -> Researcher -> Supervisor -> Writer -> Supervisor -> Reviewer
                                                          ^                        |
                                                          |---- rejected ----------|
                                              approved -> Supervisor -> FINISH
```

## Run

```bash
pip install -r requirements.txt
ollama pull qwen3:4b-instruct
cd src
python graph.py                 # regenerate the diagram
python agent.py "How solar panels generate electricity"   # CLI (human-in-the-loop)
streamlit run app.py            # web UI
```

## Deliverables

- Source code: [src/](src)
- Architecture diagram: [src/agent_graph.png](src/agent_graph.png)
- Run log (CLI): [logs/run_log.txt](logs/run_log.txt)
- Final article from the run: [src/article.md](src/article.md)
- Web UI screenshots: [screenshots/](screenshots)
