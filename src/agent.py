from langgraph.graph import StateGraph, START, END
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import MemorySaver
from state import AgentState
from nodes import supervisor_node, creative_director_node, writer_node

# 1. Initialize Graph
workflow = StateGraph(AgentState)

# 2. Add Nodes
workflow.add_node("Supervisor", supervisor_node)
workflow.add_node("Creative_Director", creative_director_node)
workflow.add_node("Writer", writer_node)

# 3. Add Edges
workflow.add_edge("Creative_Director", "Supervisor")
workflow.add_edge("Writer", "Supervisor")

# 4. Conditional Edge
workflow.add_conditional_edges(
    "Supervisor",
    lambda n_state: n_state["next_step"],
    {
        "Creative_Director": "Creative_Director",
        "Writer": "Writer",
        "FINISH": END,
    },
)

workflow.add_edge(START, "Supervisor")

# 5. Compile with Interrupt
graph = workflow.compile(
    checkpointer=MemorySaver(),
    interrupt_before=["Writer"],  # Keep the human check before writing/refining!
)

# 6. Run Loop
if __name__ == "__main__":
    print("--- Creative Writer Team (Creative Director -> Writer -> Vision Review Loop) ---")
    config = {"configurable": {"thread_id": "creative_run_1"}}

    user_input = input("Idea / Theme (or press Enter for a surprise): ").strip()
    if not user_input:
        user_input = "Surprise me with an original, imaginative story concept."

    current_input = {
        "messages": [HumanMessage(content=user_input)],
        "revision_count": 0,
    }

    # Track the final state and printed message IDs to avoid duplicates on Supervisor steps
    final_state = None
    seen_msg_ids = set()
    while True:
        try:
            # stream_mode determines what information the stream returns.
            # - "values" → Returns the entire state after each execution step.
            # - "updates" → Returns only the state updates produced by the executed nodes.
            for s in graph.stream(current_input, config=config, stream_mode="values"):  # type: ignore
                final_state = s

                if "messages" in s:
                    last_msg = s["messages"][-1]
                    msg_id = getattr(last_msg, "id", None) or (
                        last_msg.name,
                        last_msg.content,
                    )
                    if msg_id in seen_msg_ids:
                        continue
                    seen_msg_ids.add(msg_id)

                    if last_msg.name == "Creative_Director" and not s.get("current_draft"):
                        print(
                            f"\n\033[96m[Creative Director Plan]:\033[0m\n{s.get('writing_plan')}"
                        )
                    elif last_msg.name == "Writer":
                        version = s.get("revision_count", 1)
                        print(
                            f"\n\033[94m[Writer Draft (v{version})]:\033[0m\n{s.get('current_draft')}"
                        )
                    elif last_msg.name == "Creative_Director" and s.get("current_draft"):
                        color = (
                            "\033[92m"
                            if s.get("review_status") == "approved"
                            else "\033[91m"
                        )
                        print(f"\n{color}[Creative Director Review]: {last_msg.content}\033[0m")
        except Exception as e:
            print(f"Error: {e}")
            break

        # Handle Interrupt
        snapshot = graph.get_state(config)  # type: ignore
        if snapshot.next:
            print(f"\n--- Paused before {snapshot.next} ---")
            approve = input("Proceed with Writer? (yes/no): ").strip()
            if approve.lower() == "yes":
                current_input = None
            else:
                break
        else:
            print("\n--- ✅ Task Complete ---")

            # Save the final story to a file
            if final_state:
                final_story = final_state.get("current_draft")
                status = final_state.get("review_status")
                if final_story:
                    filename = "story.txt"
                    with open(filename, "w", encoding="utf-8") as f:
                        f.write(final_story)
                    label = "Approved story" if status == "approved" else "Final story (max revisions reached)"
                    print(
                        f"\n\033[92m[System]: {label} saved to '{filename}'\033[0m"
                    )
            break
