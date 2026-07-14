import random
import pandas as pd
import requests
import xml.etree.ElementTree as ET
from datetime import datetime
from langchain_core.tools import tool
from rag import get_patient_retriever, get_medical_retriever

RECORDS_FILE = "data/records.xlsx"
DOCTORS_FILE = "data/doctors.csv"
APPOINTMENTS_FILE = "data/appointments.csv"


@tool
def get_patient_record(patient_name: str) -> str:
    """Look up a patient in the clinic registry: age, gender, contact details,
    and visit summary. Use this first whenever a patient is mentioned."""
    df = pd.read_excel(RECORDS_FILE)
    rows = df[df["Name"].str.lower() == patient_name.lower()].drop_duplicates(subset=["Name", "Summary"])
    if rows.empty:
        return f"No record found for '{patient_name}'. Known patients: {df['Name'].unique().tolist()}"
    out = []
    for _, r in rows.iterrows():
        summary = r["Summary"] if pd.notna(r["Summary"]) else "(no summary on file - check visit reports)"
        out.append(f"Name: {r['Name']} | Age: {r['Age']} | Gender: {r['Gender']} | "
                   f"Address: {r['Address']} | Phone: {r['Phone_number']}\nSummary: {summary}")
    return "\n\n".join(out)


@tool
def add_patient_note(patient_name: str, note: str) -> str:
    """Add a new dated note/summary to a patient's registry record.
    Use when asked to record, add, or update patient information."""
    df = pd.read_excel(RECORDS_FILE)
    match = df[df["Name"].str.lower() == patient_name.lower()]
    if match.empty:
        return f"No record found for '{patient_name}'."
    base = match.iloc[0].copy()
    base["Summary"] = f"{datetime.now().strftime('%Y-%m-%d')}: {note}"
    df = pd.concat([df, base.to_frame().T], ignore_index=True)
    df.to_excel(RECORDS_FILE, index=False)
    return f"Note added to {patient_name}'s record: '{base['Summary']}'"


@tool
def search_patient_reports(query: str) -> str:
    """Search the detailed patient visit reports (History & Physical notes) for
    diagnoses, medications, vitals, lab results, and treatment plans.
    Use for questions about a patient's medical history or past visits."""
    results = get_patient_retriever().invoke(query)
    if not results:
        return "No matching visit reports found."
    return "\n\n---\n\n".join(doc.page_content for doc in results)


@tool
def book_appointment(patient_name: str, specialty: str) -> str:
    """Book an appointment for a patient with a doctor of the given specialty
    (General Medicine, Cardiology, Endocrinology, Pulmonology).
    Finds an available slot and confirms the booking."""
    doctors = pd.read_csv(DOCTORS_FILE)
    matches = doctors[doctors["specialty"].str.lower() == specialty.lower()]
    if matches.empty:
        return f"No doctors for '{specialty}'. Available: {', '.join(doctors['specialty'].unique())}"
    doctor = matches.iloc[0]
    slot = doctor["available_slots"].split(",")[0].strip()
    booking_id = random.randint(100000, 999999)
    record = pd.DataFrame([{
        "booking_id": booking_id, "patient_name": patient_name,
        "doctor_name": doctor["doctor_name"], "specialty": specialty,
        "slot": slot, "booked_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
    }])
    try:
        record = pd.concat([pd.read_csv(APPOINTMENTS_FILE), record], ignore_index=True)
    except FileNotFoundError:
        pass
    record.to_csv(APPOINTMENTS_FILE, index=False)
    return (f"Appointment booked! ID #{booking_id}: {patient_name} with "
            f"{doctor['doctor_name']} ({specialty}) at {slot}.")


@tool
def search_medical_info(query: str) -> str:
    """Search the medical knowledge base for disease and treatment information
    (guidelines, medications, management). Use for general medical questions,
    not patient-specific ones."""
    results = get_medical_retriever().invoke(query)
    if not results:
        return "No relevant medical information found."
    return "\n\n---\n\n".join(doc.page_content for doc in results)

@tool
def search_medical_web(condition: str) -> str:
    """Search the live NIH MedlinePlus API for current, authoritative information
    about a medical condition or disease. Use this for up-to-date general medical
    information from an external trusted source, especially when current guidance
    is important. Provide the condition name (e.g. 'diabetes', 'hypertension')."""
    try:
        url = "https://wsearch.nlm.nih.gov/ws/query"
        params = {"db": "healthTopics", "term": condition, "retmax": 2}
        response = requests.get(url, params=params, timeout=10)
        root = ET.fromstring(response.text)

        results = []
        for doc in root.findall(".//document"):
            title, snippet = "", ""
            for content in doc.findall("content"):
                name = content.get("name", "")
                text = "".join(content.itertext()).strip()
                if name == "title":
                    title = text
                elif name == "FullSummary":
                    snippet = text
            if title:
                results.append(f"{title}: {snippet[:400]}")

        if not results:
            return f"No MedlinePlus results found for '{condition}'."
        return "\n\n---\n\n".join(results)
    except Exception as e:
        return f"Could not reach MedlinePlus API: {e}"


ALL_TOOLS = [get_patient_record, add_patient_note, search_patient_reports,
             book_appointment, search_medical_info, search_medical_web]