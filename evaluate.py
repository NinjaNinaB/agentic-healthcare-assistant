from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from agent import build_agent, run_agent

load_dotenv()

examples = [
    {"query": "What condition does David Thompson have and what medication is he on?",
     "answer": "Type 2 Diabetes Mellitus, treated with metformin (increased to 1000mg twice daily)"},
    {"query": "What was Ramesh Kulkarni's diagnosis and medication?",
     "answer": "Essential hypertension, on Telmisartan 40mg once daily"},
    {"query": "What is the first-line medication for type 2 diabetes?",
     "answer": "Metformin"},
    {"query": "What was Anjali Mehra diagnosed with?",
     "answer": "Upper Respiratory Infection (J06.9)"},
]

# Build the agent that will answer the questions
agent = build_agent()

# A second LLM acts as the "judge" that grades answers
judge = ChatAnthropic(model="claude-sonnet-4-6")

results = []
for i, ex in enumerate(examples):
    # 1. Ask the agent the question (fresh memory thread each time)
    answer, _ = run_agent(agent, ex["query"], thread_id=f"eval-{i}")
    print(f"Q: {ex['query']}\nA: {answer[:600]}...\n")

    # 2. Ask the judge whether the answer matches the reference
    grading_prompt = (
        f"You are grading an AI assistant's answer for factual accuracy.\n\n"
        f"Question: {ex['query']}\n"
        f"Reference (correct) answer: {ex['answer']}\n"
        f"Assistant's answer: {answer}\n\n"
        f"Does the assistant's answer CONTAIN the key facts from the reference "
        f"answer? The assistant's answer may include extra detail or formatting — "
        f"that is fine, as long as the core facts are present and accurate. "
        f"Reply with exactly one word: CORRECT or INCORRECT."
    )
    verdict = judge.invoke(grading_prompt).content.strip().upper()
    results.append((ex["query"], verdict))

correct = sum(1 for _, v in results if "INCORRECT" not in v)
print("=" * 60)
for query, verdict in results:
    label = "CORRECT" if "INCORRECT" not in verdict else "INCORRECT"
    print(f"{label:<12} {query}")
print("=" * 60)
print(f"Score: {correct}/{len(examples)} correct")