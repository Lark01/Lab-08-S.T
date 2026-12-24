from typing import Annotated, List, TypedDict
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    messages: Annotated[List, add_messages] # the add_messages reducer merges the new messages with existing ones, normally appending new messages or replacing messages with matching IDs.
    writing_plan: str # genre, topic, tone, and outline from the Creative Director
    current_draft: str # latest story draft from the Writer
    review_status: str # "approved" or "rejected"
    feedback: str # vision alignment feedback from the Creative Director
    revision_count: int # tracks draft/refinement iterations
    next_step: str # "Creative_Director", "Writer", or "FINISH"
