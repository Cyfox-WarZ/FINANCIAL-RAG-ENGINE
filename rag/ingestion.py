from pathlib import Path
import json
import pymupdf

from langchain_text_splitters import RecursiveCharacterTextSplitter
from config import DATA_DIR, CHUNK_SIZE, CHUNK_OVERLAP


def load_documents():
    manifest_path = DATA_DIR / "manifest.json"

    with manifest_path.open(encoding="utf-8") as file:
        filings = json.load(file)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ".", " "]
    )

    documents = []

    for filing in filings:
        pdf_path = DATA_DIR / filing["filename"]

        if not pdf_path.is_file():
            raise FileNotFoundError(pdf_path)

        print(f"Processing: {pdf_path.name}")
        initial_count = len(documents)

        with pymupdf.open(pdf_path) as pdf:
            for page_number, page in enumerate(pdf, start=1):
                text = page.get_text(sort=True)

                if not text.strip():
                    continue

                chunks = splitter.split_text(text)

                for chunk_number, chunk in enumerate(chunks):
                    documents.append({
                        "chunk_id": (
                            f"{filing['ticker']}-"
                            f"{filing['fiscal_year']}-"
                            f"p{page_number}-c{chunk_number}"
                        ),
                        "company": filing["company"],
                        "ticker": filing["ticker"],
                        "fiscal_year": filing["fiscal_year"],
                        "source": pdf_path.name,
                        "page": page_number,
                        "text": chunk
                    })

        count = len(documents) - initial_count

        if count == 0:
            raise ValueError(f"No text extracted from {pdf_path.name}")

        print(f"Created {count} chunks")

    if not documents:
        raise ValueError("No financial documents were loaded.")

    return documents


if __name__ == "__main__":
    documents = load_documents()
    print(f"Total chunks: {len(documents)}")
    print(json.dumps(documents[0], indent=2))
