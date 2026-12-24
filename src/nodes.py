from langchain_ollama import ChatOllama
from langchain_core.messages import AIMessage, SystemMessage, HumanMessage
from tools import analyze_draft
import re

# High-creativity model for the Creative Director (planning & vision review)
llm_creative = ChatOllama(model="llama3.1:8b", temperature=0.95, num_predict=700)
# Writer model for drafting and refining stories
llm_writer = ChatOllama(model="llama3.1:8b", temperature=0.7, num_predict=700)

MAX_REVISIONS = 3


def supervisor_node(state):
    """Strict Routing Logic"""
    last_message = state["messages"][-1]

    # 1. If it's the start, go to Creative Director to plan genre/topic
    if not last_message.name:
        return {"next_step": "Creative_Director"}

    # 2. If Creative Director just finished, check whether it was a plan or a review
    if last_message.name == "Creative_Director":
        # Initial plan is ready -> send to Writer
        if not state.get("current_draft"):
            return {"next_step": "Writer"}

        # Review finished -> approve or stop at max revisions, else refine
        if (
            state.get("review_status") == "approved"
            or state.get("revision_count", 0) >= MAX_REVISIONS
        ):
            return {"next_step": "FINISH"}
        else:
            return {"next_step": "Writer"}

    # 3. If Writer just finished, send back to Creative Director for vision check
    if last_message.name == "Writer":
        return {"next_step": "Creative_Director"}

    return {"next_step": "FINISH"}


def extract_story(text: str) -> str:
    """Cleans optional <think> tags and outer markdown fences from the story."""
    # Remove any <think>...</think> blocks emitted by reasoning models
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    # Unwrap outer markdown code fence if the model wrapped the story in one
    fence_match = re.match(r"^```(?:\w+)?\s*(.*?)\s*```$", cleaned, re.DOTALL)
    if fence_match:
        return fence_match.group(1).strip()
    return cleaned


def creative_director_node(state):
    """Creates the high-creativity writing plan or reviews the draft against the vision."""
    current_draft = state.get("current_draft", "")

    # Planning Mode: no draft written yet
    if not current_draft:
        user_request = state["messages"][0].content
        system_prompt = (
            "You are a bold, imaginative Creative Director leading a creative writing team."
        )
        user_prompt = f"""The user's seed idea / theme is: "{user_request}"

If the user left it open-ended, invent an original, unexpected concept completely on your own.

TASK: Design a vivid creative writing plan for a short story (~200-350 words).
Include ALL of the following clearly labeled sections:
- **Genre:** (e.g., magical realism, noir sci-fi, cozy fantasy, speculative thriller, etc.)
- **Topic / Premise:** (a fresh, compelling hook)
- **Tone & Mood:** (specific emotional atmosphere and prose style)
- **Key Elements (Setting & Characters):** (vivid setting and 1-2 memorable characters)
- **Plot Outline (3-4 Beats):** (beginning, escalation, twist/turn, resonant ending)

Be highly creative, specific, and inspiring so the Writer can bring your exact vision to life."""

        response = llm_creative.invoke(
            [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]
        )
        plan = extract_story(str(response.content))

        return {
            "messages": [AIMessage(content=plan, name="Creative_Director")],
            "writing_plan": plan,
        }

    # Vision Review Mode: evaluate the Writer's draft against the plan
    print("\n[Creative Director] Checking draft against vision...")
    writing_plan = state.get("writing_plan", "")

    # 1. Run basic draft analysis tool
    draft_stats = analyze_draft.invoke(current_draft)

    # 2. Check for tool errors or evaluate creative vision alignment
    if "Error" in draft_stats:
        review = f"The draft failed basic checks. {draft_stats}"
        status = "rejected"
    else:
        system_prompt = (
            "You are a high-creativity Creative Director reviewing your Writer's draft against your vision."
        )
        user_prompt = f"""ORIGINAL CREATIVE PLAN / VISION:
{writing_plan}

DRAFT STATS:
{draft_stats}

WRITER'S DRAFT:
{current_draft}

TASK: Evaluate whether this draft faithfully and vividly fulfills your creative vision (genre, tone & mood, key setting/characters, and all plot outline beats).

OUTPUT RULE:
- Start your VERY FIRST line with exactly `APPROVED` if the draft matches your vision well.
- Otherwise, start your VERY FIRST line with exactly `REJECTED`, followed by specific, actionable creative feedback telling the Writer what to refine or deepen to match your vision."""

        response = llm_creative.invoke(
            [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]
        )
        response_text = extract_story(str(response.content))
        lines = response_text.strip().splitlines()
        first_line = lines[0].upper() if lines else ""

        if "APPROVED" in first_line and "REJECTED" not in first_line:
            status = "approved"
            remainder = "\n".join(lines[1:]).strip()
            review = remainder if remainder else "Draft matches the creative vision."
        elif "REJECTED" in first_line:
            status = "rejected"
            remainder = "\n".join(lines[1:]).strip()
            review = remainder if remainder else response_text
        elif "APPROVED" in response_text.upper() and "REJECTED" not in response_text.upper():
            status = "approved"
            review = response_text
        else:
            status = "rejected"
            review = response_text

    return {
        "messages": [
            AIMessage(
                content=f"Status: {status.upper()}. {review}",
                name="Creative_Director",
            )
        ],
        "review_status": status,
        "feedback": review,
    }


def writer_node(state):
    """Writes the initial story or refines it based on Creative Director feedback."""
    writing_plan = state.get("writing_plan", "")
    current_draft = state.get("current_draft", "")
    feedback = state.get("feedback", "")
    revision_count = state.get("revision_count", 0)

    system_prompt = "You are a talented Creative Writer."
    if feedback:
        user_prompt = f"""The Creative Director reviewed your previous draft and asked for refinements to match the vision.

CREATIVE PLAN / VISION:
{writing_plan}

YOUR PREVIOUS DRAFT:
{current_draft}

CREATIVE DIRECTOR'S FEEDBACK:
"{feedback}"

TASK: Rewrite and refine the story to address every piece of feedback while preserving the creative plan's genre, tone, characters, and plot beats. Target ~200-350 words.
OUTPUT RULE: Output ONLY the revised story (starting with its title). Do NOT include any commentary, notes, or explanation."""
    else:
        user_prompt = f"""CREATIVE PLAN / VISION:
{writing_plan}

TASK: Write a vivid, engaging short story (~200-350 words) that faithfully brings this creative plan to life—capturing its genre, tone & mood, key setting/characters, and every beat of the plot outline.
OUTPUT RULE: Output ONLY the story (starting with its title). Do NOT include any commentary, notes, or explanation."""

    response = llm_writer.invoke(
        [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]
    )
    clean_draft = extract_story(str(response.content))

    return {
        "messages": [AIMessage(content=clean_draft, name="Writer")],
        "current_draft": clean_draft,
        "revision_count": revision_count + 1,
    }
