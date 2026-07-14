from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.memory import MemorySaver
from tools import ALL_TOOLS

load_dotenv()

SYSTEM_PROMPT = """You are an Agentic Healthcare Assistant for a medical clinic.

You help clinic staff and patients' families by:
- Looking up patients in the registry and their detailed visit reports
- Summarizing medical histories clearly for non-medical readers
- Booking appointments with the right specialist for the patient's condition
- Adding notes to patient records when asked
- Searching the medical knowledge base for treatment information

Rules:
- Always check the patient's registry record and visit reports before booking,
  so the specialty matches their condition.
- For multi-part requests, complete every part before your final answer.
- You provide administrative help and general information, not medical advice.
  Recommend consulting the doctor for medical decisions.
"""


def build_agent():
    llm = ChatAnthropic(model="claude-sonnet-4-6")
    return create_react_agent(
        llm, tools=ALL_TOOLS, prompt=SYSTEM_PROMPT, checkpointer=MemorySaver()
    )


def run_agent(agent, user_message: str, thread_id: str = "session-1"):
    """Send one message to the agent, return (final_answer, tool_log)."""
    config = {"configurable": {"thread_id": thread_id}}
    result = agent.invoke({"messages": [("user", user_message)]}, config)
    tool_log = []
    for msg in result["messages"]:
        if getattr(msg, "tool_calls", None):
            for call in msg.tool_calls:
                tool_log.append(f"Called tool: {call['name']}({call['args']})")
    return result["messages"][-1].content, tool_log


if __name__ == "__main__":
    agent = build_agent()
    print("Healthcare Assistant ready. Type 'quit' to exit.\n")
    while True:
        user_input = input("You: ")
        if user_input.lower() in ("quit", "exit"):
            break
        answer, log = run_agent(agent, user_input)
        for line in log:
            print(f"  [{line}]")
        print(f"\nAssistant: {answer}\n")