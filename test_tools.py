from tools import get_patient_record, search_patient_reports, book_appointment, search_medical_info

print(get_patient_record.invoke({"patient_name": "David Thompson"}))
print()
print(search_patient_reports.invoke({"query": "David Thompson diabetes medications"})[:300])
print()
print(book_appointment.invoke({"patient_name": "David Thompson", "specialty": "Endocrinology"}))
print()
print(search_medical_info.invoke({"query": "diabetes first-line treatment"})[:300])