import os
import pandas as pd
from pathlib import Path
from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic

load_dotenv()

print("Anthropic key loaded:", bool(os.getenv("ANTHROPIC_API_KEY")))

records = pd.read_excel("data/records.xlsx")
print(f"Patient registry loaded: {len(records)} rows")
print("Patients:", records["Name"].unique().tolist())

pdfs = list(Path("data/patient_reports").glob("*.pdf"))
print(f"Patient report PDFs found: {len(pdfs)}")

docs = list(Path("data/medical_docs").glob("*.txt"))
print(f"Medical knowledge docs found: {len(docs)}")

llm = ChatAnthropic(model="claude-sonnet-4-6")
reply = llm.invoke("Say 'setup complete' and nothing else.")
print("Claude says:", reply.content)