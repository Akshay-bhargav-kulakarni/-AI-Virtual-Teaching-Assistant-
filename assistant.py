# AI Virtual Teaching Assistant (Basic Prototype)
# Required packages: transformers, torch, PyPDF2, nltk

from transformers import pipeline
import PyPDF2
import nltk
import os

nltk.download('punkt')

# Load summarizer and question-answering pipeline
summarizer = pipeline("summarization", model="facebook/bart-large-cnn")
qa_pipeline = pipeline("question-answering", model="distilbert-base-uncased-distilled-squad")

def extract_text_from_pdf(pdf_path):
    with open(pdf_path, 'rb') as f:
        reader = PyPDF2.PdfReader(f)
        text = ""
        for page in reader.pages:
            text += page.extract_text()
        return text

def summarize_text(text, max_chunk=500):
    chunks = nltk.tokenize.sent_tokenize(text)
    current_chunk = []
    current_length = 0
    summaries = []
    
    for sentence in chunks:
        if current_length + len(sentence.split()) <= max_chunk:
            current_chunk.append(sentence)
            current_length += len(sentence.split())
        else:
            summary = summarizer(' '.join(current_chunk), max_length=150, min_length=30, do_sample=False)[0]['summary_text']
            summaries.append(summary)
            current_chunk = [sentence]
            current_length = len(sentence.split())

    if current_chunk:
        summary = summarizer(' '.join(current_chunk), max_length=150, min_length=30, do_sample=False)[0]['summary_text']
        summaries.append(summary)
    
    return '
'.join(summaries)

def answer_question(context, question):
    result = qa_pipeline({'context': context, 'question': question})
    return result['answer']

if __name__ == "__main__":
    print("AI Virtual Teaching Assistant")
    file_path = input("Enter the path to your PDF textbook: ").strip()
    
    if not os.path.exists(file_path):
        print("File not found.")
        exit()

    print("Extracting and summarizing text...")
    full_text = extract_text_from_pdf(file_path)
    summary = summarize_text(full_text)
    print("
--- SUMMARY ---
")
    print(summary)

    while True:
        user_question = input("
Ask a question (or type 'exit'): ")
        if user_question.lower() == 'exit':
            break
        answer = answer_question(full_text, user_question)
        print(f"Answer: {answer}")
