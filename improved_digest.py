
import re
from pathlib import Path

import chromadb
import sqlite3
import numpy as np
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------
DB_DIR = "./chroma_db"
BATCH_SIZE = 64

CHAPTER_LEVEL = 1
SECTION_LEVEL = 2

MAX_WORDS = 256
MIN_WORDS = 50
SIMILARITY_THRESHOLD = 0.34

EXCLUDED_PAGE_RANGES = [(1, 23), (497, 531)]

BOOKS = [
    {
        "path": "books/technical-analysis-of-the-financial-markets-9781101659199.pdf",
        "start_page": 24,
        "end_page": 487
    },
    {
        "path": "books/Quantitative Trading How to Build Your Own Algorithmic Trading Business.pdf",
        "start_page": 23,
        "end_page": 184
    }
]
# 2. Load models and database
embedding_model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)
#vector dattabase
client = chromadb.PersistentClient(path=DB_DIR)
#book content database
connection_sql = sqlite3.connect("book_sections.db")
cursor = connection_sql.cursor()

#vector database set up
try:
    client.delete_collection(name="my_books_semantic")
    print("Existing collection deleted.")
except Exception:
    print("Collection did not exist.")

collection = client.get_or_create_collection(
    name="my_books_semantic"
)

#book sections database set up
cursor.execute("DROP TABLE IF EXISTS book_sections")
cursor.execute("""
    CREATE TABLE IF NOT EXISTS book_sections (
        source TEXT NOT NULL,
        chapter TEXT NOT NULL,
        section TEXT NOT NULL,
        text TEXT NOT NULL,
        PRIMARY KEY (source, chapter, section)
    )
""")

connection_sql.commit()

#page cutting to remove unnecessary pages like cover, table of contents, etc. and only keep the main content of the book
def is_excluded(page_number, start_page, end_page):
    return not (start_page <= page_number <= end_page)
# --------------------------------------------------
# 2. Extract PDF outline
# --------------------------------------------------

def outline_headers(reader, start_page, end_page):
    headers = []

    def walk(items, level=1):
        for item in items:
            if isinstance(item, list):
                yield from walk(item, level + 1)
            else:
                try:
                    page = reader.get_destination_page_number(item) + 1
                except (ValueError, TypeError):
                    continue

                yield {
                    "level": level,
                    "title": item.title.strip(),
                    "page": page
                }

    for header in walk(reader.outline):
        if not is_excluded(header["page"], start_page, end_page):
            headers.append(header)
    # Normalize levels so that the deepest level is SECTION_LEVEL
    deepest = max(header["level"] for header in headers)

    for header in headers:
        header["level"] -= deepest - SECTION_LEVEL
    return headers


# --------------------------------------------------
# 3. Extract all pages into one continuous text
# --------------------------------------------------

def extract_pdf_text(pdf_path, start_page, end_page):
    reader = PdfReader(pdf_path)

    full_text = ""
    page_spans = []

    for page_number, page in enumerate(reader.pages, start=1):

        page_text = (page.extract_text() or "").strip()

        # Preserve page positions even when a page is excluded
        if is_excluded(page_number, start_page, end_page):
            page_text = ""

        start = len(full_text)
        full_text += page_text + "\n\n"
        end = start + len(page_text)

        page_spans.append({
            "page": page_number,
            "start": start,
            "end": end
        })

    headers = outline_headers(reader, start_page, end_page)

    return full_text, page_spans, headers

# --------------------------------------------------
# 4.1. Build a search pattern from an outline title
# --------------------------------------------------
CAPITALS_RATIO = 0.8

def squash(text, start=0, end=None):
    """Keep only letters and digits, in lowercase, and remember where each
    one came from so a match can be mapped back to the original text.

    In the extracted text, words can be split by tabs, line breaks, a page
    break, punctuation the PDF stores as a different character, or even
    spaces inside a word ("A H I G H - B E T A"). Squashing removes all of
    these: "A H I G H - B E T A" -> "ahighbeta".
    """

    if end is None:
        end = len(text)

    letters = []
    positions = []

    for i in range(start, end):
        if text[i].isalnum():
            letters.append(text[i].lower())
            positions.append(i)

    return "".join(letters), positions

def mostly_capitals(text):

    letters = [c for c in text if c.isalpha()]

    if not letters:
        return False

    capitals = sum(c.isupper() for c in letters)

    return capitals >= CAPITALS_RATIO * len(letters)


# --------------------------------------------------
# 4.2. Find the heading on its outline page
# --------------------------------------------------

def find_heading(full_text, page_spans, header, search_from=0):
    """Return the character position of the heading, or None if not found.

    search_from stops the search from going back before the previous
    heading when several outline entries start on the same page.
    """

    page = header["page"]
    span = page_spans[page - 1]

    start = max(span["start"], search_from)

    # Let the match run onto the next page: some headings start at the
    # bottom of a page and finish at the top of the next one
    if page < len(page_spans):
        end = page_spans[page]["end"]
    else:
        end = span["end"]

    title, _ = squash(header["title"])

    if not title:
            return None
    
    page_letters, positions = squash(full_text, start, end)
    
    found = page_letters.find(title)

    while found != -1:
    
            # Map the match back to positions in full_text
            heading_start = positions[found]
            heading_end = positions[found + len(title) - 1] + 1
    
            # The heading must start on its outline page
            if heading_start > span["end"]:
                break
    
            # Headings start on their own line and are printed in capitals
            # (one is "McCLELLAN OSCILLATOR"). A sentence that mentions the
            # same words ("...the six basic tenets of Dow Theory") is neither
            on_own_line = (
                heading_start == 0
                or full_text[heading_start - 1] == "\n"
            )
    
            if on_own_line and mostly_capitals(
                full_text[heading_start:heading_end]
            ):
                return heading_start
    
            found = page_letters.find(title, found + 1)
    return None


# --------------------------------------------------
# 4. Convert outline entries into text sections
# --------------------------------------------------

def build_sections(full_text, page_spans, headers):

    # Convert outline page numbers into character positions
    events = []
    last_position = 0
    
    for header in headers:
    
        page = header["page"]
    
        if page < 1 or page > len(page_spans):
            continue
    
        # Only chapter and section entries define boundaries
        if header["level"] not in (CHAPTER_LEVEL, SECTION_LEVEL):
            continue
    
        position = None
    
        if header["level"] == SECTION_LEVEL:
            position = find_heading(
                full_text, page_spans, header, last_position
            )
    
            if position is None:
                print(
                    f"Heading not found on page {page}, "
                    f"cutting at the page start: {header['title']}"
                )
    
        if position is None:
            # Chapter titles are banner images, not text, and every chapter
            # starts on a new page, so the page start is the right cut
            position = max(page_spans[page - 1]["start"], last_position)
    
        events.append({
            "position": position,
            "level": header["level"],
            "title": header["title"]
        })
    
            # Positions only move forward, so the list is already in order
        last_position = position

    # Keep original outline order when entries share a page
    events.sort(key=lambda x: x["position"])

    sections = []

    current_chapter = None
    current_section = None
    section_number = 0
    current_position = 0

    for event in events:

        position = event["position"]

        
        
        # Save text preceding this outline entry
        if position > current_position:
            sections.append({
                "text": full_text[current_position:position],
                "chapter": current_chapter,
                "section": current_section,
                "start": current_position,
                "end": position
            })

        # Update the active chapter or section
        if event["level"] == CHAPTER_LEVEL:
            current_chapter = event["title"]
            current_section = None
            section_number = 0

        elif event["level"] == SECTION_LEVEL:
            section_number += 1
            current_section = f"{section_number} {event['title']}"

        current_position = position

    # Save the remaining text
    if current_position < len(full_text):
        sections.append({
            "text": full_text[current_position:],
            "chapter": current_chapter,
            "section": current_section,
            "start": current_position,
            "end": len(full_text)
        })

    return sections


# --------------------------------------------------
# 5. Semantic chunking with character positions
# --------------------------------------------------

def semantic_chunk_with_spans(
    text,
    max_words=MAX_WORDS,
    min_words=MIN_WORDS,
    similarity_threshold=SIMILARITY_THRESHOLD
):

    # Find sentence boundaries while retaining original positions
    sentence_spans = []
    split_pattern = re.compile(r"(?<=[.!?])\s+")

    start = 0

    for match in split_pattern.finditer(text):
        end = match.start()

        sentence = text[start:end].strip()

        if sentence:
            left = start + len(text[start:end]) - len(text[start:end].lstrip())
            right = start + len(text[start:end].rstrip())

            sentence_spans.append({
                "text": re.sub(r"\s+", " ", sentence),
                "start": left,
                "end": right
            })

        start = match.end()

    # Last sentence
    sentence = text[start:].strip()

    if sentence:
        left = start + len(text[start:]) - len(text[start:].lstrip())
        right = start + len(text[start:].rstrip())

        sentence_spans.append({
            "text": re.sub(r"\s+", " ", sentence),
            "start": left,
            "end": right
        })

    if not sentence_spans:
        return []

    sentences = [s["text"] for s in sentence_spans]

    embeddings = embedding_model.encode(
        sentences,
        normalize_embeddings=True,
        convert_to_numpy=True
    )

    chunks = []
    current = []
    current_words = 0

    def save_chunk():
        if not current:
            return

        chunks.append({
            "text": " ".join(s["text"] for s in current),
            "start": current[0]["start"],
            "end": current[-1]["end"]
        })

    for i, sentence in enumerate(sentence_spans):

        word_count = len(sentence["text"].split())

        should_split = False

        if current:

            similarity = float(
                np.dot(embeddings[i - 1], embeddings[i])
            )

            # Split when the topic changes or the chunk is too large
            if (
                current_words >= min_words
                and similarity < similarity_threshold
            ):
                should_split = True

            if current_words + word_count > max_words:
                should_split = True

        if should_split:
            save_chunk()
            current = []
            current_words = 0

        current.append(sentence)
        current_words += word_count

    save_chunk()

    return chunks


# --------------------------------------------------
# 6. Map character positions to PDF pages
# --------------------------------------------------

def get_page_number(position, page_spans):

    for page in page_spans:
        if page["start"] <= position <= page["end"]:
            return page["page"]

    # Fallback for positions in page separators
    previous_pages = [
        page["page"]
        for page in page_spans
        if page["end"] < position
    ]

    if previous_pages:
        return previous_pages[-1]

    return page_spans[0]["page"]


# --------------------------------------------------
# 7. Complete ingestion
# --------------------------------------------------

def ingest_book(pdf_path, start_page, end_page):

    pdf_path = Path(pdf_path)

    full_text, page_spans, headers = extract_pdf_text(pdf_path, start_page, end_page)

    sections = build_sections(
        full_text,
        page_spans,
        headers
    )

    # Add sections to the book_sections database
    for section in sections:
        cursor.execute("""
            INSERT OR REPLACE INTO book_sections (source, chapter, section, text)
            VALUES (?, ?, ?, ?)
        """, (
            pdf_path.stem,
            section["chapter"] or "",
            section["section"] or "",
            section["text"]
        ))

    connection_sql.commit()    

    #continue with semantic chunking and embedding
    documents = []
    metadatas = []
    ids = []

    chunk_index = 0

    for section in sections:

        section_text = section["text"].strip()

        if not section_text:
            continue

        chunks = semantic_chunk_with_spans(section_text)

        for chunk in chunks:

            # Convert section-relative offsets to book-relative offsets
            absolute_start = section["start"] + chunk["start"]
            absolute_end = section["start"] + chunk["end"]

            start_page = get_page_number(
                absolute_start, page_spans
            )

            end_page = get_page_number(
                absolute_end, page_spans
            )

            document = chunk["text"]

            # Add structural context to the embedded text
            context = []

            if section["chapter"]:
                context.append(f"Chapter: {section['chapter']}")

            if section["section"]:
                context.append(f"Section: {section['section']}")

            if context:
                document_for_embedding = (
                    "\n".join(context) + "\n\n" + document
                )
            else:
                document_for_embedding = document

            metadata = {
                "source": pdf_path.stem,
                "start_page": start_page,
                "end_page": end_page,
                "chunk": chunk_index
            }

            if section["chapter"]:
                metadata["chapter"] = section["chapter"]

            if section["section"]:
                metadata["section"] = section["section"]

            documents.append(document_for_embedding)
            metadatas.append(metadata)

            ids.append(
                f"{pdf_path.stem}_c{chunk_index}"
            )

            chunk_index += 1

    # Embed and upsert in batches
    batch_size = BATCH_SIZE

    for i in range(0, len(documents), batch_size):

        batch_docs = documents[i:i + batch_size]
        batch_meta = metadatas[i:i + batch_size]
        batch_ids = ids[i:i + batch_size]

        embeddings = embedding_model.encode(
            batch_docs,
            normalize_embeddings=True
        ).tolist()

        collection.upsert(
            ids=batch_ids,
            documents=batch_docs,
            metadatas=batch_meta,
            embeddings=embeddings
        )

    print(f"Book: {pdf_path.name}")
    print(f"Outline entries: {len(headers)}")
    print(f"Sections processed: {len(sections)}")
    print(f"Chunks created: {chunk_index}")


# --------------------------------------------------
# 8. Run ingestion
# --------------------------------------------------
for book in BOOKS:
    ingest_book(book["path"], book["start_page"], book["end_page"])

connection_sql.close()