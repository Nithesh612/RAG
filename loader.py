from langchain_community.document_loaders import PyPDFLoader

# PDF file path
pdf_path = "data/documents/profile.pdf"

# Load PDF
loader = PyPDFLoader(pdf_path)
documents = loader.load()

# Display PDF content
print("PDF loaded successfully!")

for document in documents:
    print(document.page_content)