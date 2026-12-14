from pathlib import Path
from pypdf import PdfReader
import chromadb
import semantic_chunking
from sentence_transformers import SentenceTransformer

# 1. Configuration
BOOKS_DIR = Path("books")
DB_DIR = "./chroma_db"
CHUNK_WORDS = 200
OVERLAP_WORDS = 75
BATCH_SIZE = 64

# 2. Load models and database
embedding_model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

client = chromadb.PersistentClient(path=DB_DIR)

try:
    client.delete_collection(name="my_books_semantic")
    print("Existing collection deleted.")
except Exception:
    print("Collection did not exist.")

collection = client.get_or_create_collection(
    name="my_books_semantic"
)

# 3. Split text into overlapping word chunks(outdated, replaced by semantic_chunking)
def split_into_chunks(text):
    words = text.split()
    chunks = []
    start = 0

    while start < len(words):
        end = min(start + CHUNK_WORDS, len(words))
        chunk = " ".join(words[start:end])

        if chunk.strip():
            chunks.append(chunk)

        if end == len(words):
            break

        start = end - OVERLAP_WORDS

    return chunks


# 4. Read PDFs and prepare records
records = []

for pdf_path in sorted(BOOKS_DIR.glob("*.pdf")):
    reader = PdfReader(str(pdf_path))

    print(f"Reading {pdf_path.name}: {len(reader.pages)} pages")

    for page_index, page in enumerate(reader.pages):
        text = page.extract_text() or ""

        if not text.strip():
            print(
                f"Warning: No extractable text on "
                f"{pdf_path.name}, page {page_index + 1}"
            )
            continue

        chunks = semantic_chunking.semantic_chunk(
            text,
            max_words=256,
            min_words=50,
            similarity_threshold=0.34
        )

        for chunk_index, chunk in enumerate(chunks):
            record_id = (
                f"{pdf_path.stem}_p{page_index + 1}"
                f"_c{chunk_index}"
            )

            records.append({
                "id": record_id,
                "text": chunk,
                "metadata": {
                    "source": pdf_path.name,
                    "page": page_index + 1,
                    "chunk": chunk_index
                }
            })

# 5. Embed and upsert in batches
for start in range(0, len(records), BATCH_SIZE):
    batch = records[start:start + BATCH_SIZE]

    texts = [record["text"] for record in batch]
    embeddings = embedding_model.encode(texts).tolist()

    collection.upsert(
        ids=[record["id"] for record in batch],
        documents=texts,
        embeddings=embeddings,
        metadatas=[record["metadata"] for record in batch]
    )

    print(
        f"Processed {min(start + BATCH_SIZE, len(records))}"
        f" / {len(records)} chunks"
    )

print(f"Finished. Total chunks: {len(records)}")