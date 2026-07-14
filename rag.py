from langchain_community.document_loaders import DirectoryLoader, TextLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from pathlib import Path

PATIENT_INDEX = "faiss_patients"
MEDICAL_INDEX = "faiss_medical"


def get_embeddings():
    # Small, fast, free embedding model that runs on your Mac
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")


def build_indexes():
    embeddings = get_embeddings()
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)

    # Index 1: patient report PDFs
    patient_docs = []
    for pdf in Path("data/patient_reports").glob("*.pdf"):
        patient_docs.extend(PyPDFLoader(str(pdf)).load())
    patient_chunks = splitter.split_documents(patient_docs)
    FAISS.from_documents(patient_chunks, embeddings).save_local(PATIENT_INDEX)
    print(f"Patient index: {len(patient_docs)} pages -> {len(patient_chunks)} chunks -> '{PATIENT_INDEX}/'")

    # Index 2: medical knowledge base
    med_docs = DirectoryLoader("data/medical_docs", glob="*.txt", loader_cls=TextLoader).load()
    med_chunks = splitter.split_documents(med_docs)
    FAISS.from_documents(med_chunks, embeddings).save_local(MEDICAL_INDEX)
    print(f"Medical index: {len(med_docs)} docs -> {len(med_chunks)} chunks -> '{MEDICAL_INDEX}/'")


def get_patient_retriever():
    vs = FAISS.load_local(PATIENT_INDEX, get_embeddings(), allow_dangerous_deserialization=True)
    return vs.as_retriever(search_kwargs={"k": 8})


def get_medical_retriever():
    vs = FAISS.load_local(MEDICAL_INDEX, get_embeddings(), allow_dangerous_deserialization=True)
    return vs.as_retriever(search_kwargs={"k": 3})


if __name__ == "__main__":
    build_indexes()
    print("\n--- Patient index test: 'David Thompson diabetes' ---")
    print(get_patient_retriever().invoke("David Thompson diabetes follow-up")[0].page_content[:300])
    print("\n--- Medical index test: 'diabetes treatment' ---")
    print(get_medical_retriever().invoke("first-line diabetes medication")[0].page_content[:300])