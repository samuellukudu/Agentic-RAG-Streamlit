import os
from pathlib import Path
from tqdm import tqdm
import io
from io import BytesIO
import fitz
import base64
from PIL import Image
import concurrent.futures
from concurrent.futures import ThreadPoolExecutor
import multiprocessing
import sqlite3
import numpy as np
import pandas as pd
import zlib

# --- NumPy Array to BLOB conversion for SQLite ---
def adapt_array(arr: np.ndarray) -> sqlite3.Binary:
    """Adapts a NumPy array to a binary format for SQLite BLOB storage."""
    out = io.BytesIO()
    np.save(out, arr)
    out.seek(0)
    return sqlite3.Binary(out.read())

def convert_array(text: bytes) -> np.ndarray:
    """Converts binary data from a SQLite BLOB back to a NumPy array."""
    out = io.BytesIO(text)
    out.seek(0)
    return np.load(out)

# Register the NumPy array adapter and converter
sqlite3.register_adapter(np.ndarray, adapt_array)
sqlite3.register_converter("array", convert_array)

# --- Core Functions ---
def pdf_to_compressed_base64_pngs(pdf_path, max_size=(1024, 1024), compression_level=9, progress_callback=None):
    """Converts each page of a PDF to a PNG, compresses it, and then encodes to Base64.
    
    Args:
        pdf_path: Path to the PDF file
        max_size: Maximum size tuple for the output images
        compression_level: zlib compression level (0-9)
        progress_callback: Optional callback function(current, total, description) for progress updates
    """
    doc = fitz.open(pdf_path)
    
    def process_page(page_num):
        page = doc.load_page(page_num)
        rect = page.rect
        scale = min(max_size[0] / rect.width, max_size[1] / rect.height)
        pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale))
        png_bytes = pix.tobytes("png")
        compressed_bytes = zlib.compress(png_bytes, level=compression_level)
        return base64.b64encode(compressed_bytes).decode('utf-8')
    
    base64_encoded_pngs = [None] * doc.page_count
    futures_to_page = {}
    completed = 0
    total = doc.page_count
    
    with concurrent.futures.ThreadPoolExecutor(max_workers=multiprocessing.cpu_count()) as executor:
        for page_num in range(doc.page_count):
            future = executor.submit(process_page, page_num)
            futures_to_page[future] = page_num
        
        desc = f"Processing & Compressing {Path(pdf_path).name}"
        if progress_callback:
            for future in concurrent.futures.as_completed(futures_to_page):
                page_num = futures_to_page[future]
                base64_encoded_pngs[page_num] = future.result()
                completed += 1
                progress_callback(completed, total, desc)
        else:
            for future in tqdm(concurrent.futures.as_completed(futures_to_page), total=doc.page_count, desc=desc):
                page_num = futures_to_page[future]
                base64_encoded_pngs[page_num] = future.result()
    
    doc.close()
    return base64_encoded_pngs

def decompress_base64_to_pillow(compressed_base64_string: str) -> Image:
    """Decodes a Base64 string, decompresses it, and converts it into a Pillow Image."""
    try:
        compressed_bytes = base64.b64decode(compressed_base64_string)
        original_png_bytes = zlib.decompress(compressed_bytes)
        image_stream = BytesIO(original_png_bytes)
        image = Image.open(image_stream)
        return image
    except Exception as e:
        print(f"Error converting compressed Base64 to Pillow Image: {e}")
        return None

def generate_mock_embedding(image_base64: str, dimensions: int = 128) -> np.ndarray:
    """Generates a mock embedding for a given image as a NumPy array."""
    np.random.seed(len(image_base64))
    return np.random.rand(dimensions).astype(np.float32)

def setup_database(db_path: str, drop_existing: bool = False) -> sqlite3.Connection:
    """Sets up the SQLite database and creates the table with a unique constraint.
    
    Args:
        db_path: Path to the SQLite database file
        drop_existing: If True, drops the existing table before creating a new one
    """
    # Use check_same_thread=False to allow connections across threads (needed for Streamlit)
    con = sqlite3.connect(db_path, detect_types=sqlite3.PARSE_DECLTYPES, check_same_thread=False)
    cur = con.cursor()
    if drop_existing:
        cur.execute("DROP TABLE IF EXISTS building_codes")
    # <-- 1. ADD PRIMARY KEY TO ENFORCE UNIQUENESS -->
    cur.execute("""
    CREATE TABLE IF NOT EXISTS building_codes (
        source TEXT,
        page_number INTEGER,
        image_base64 TEXT,
        embedding array,
        PRIMARY KEY (source, page_number)
    );
    """)
    con.commit()
    return con

def process_and_insert_data(con: sqlite3.Connection, pdf_directory: str, progress_callback=None, status_callback=None):
    """Processes all PDFs and inserts the data, ignoring any duplicates.
    
    Args:
        con: SQLite connection
        pdf_directory: Directory containing PDF files
        progress_callback: Optional callback function(current, total, description) for progress updates
        status_callback: Optional callback function(message) for status updates
    """
    pdf_paths = list(Path(pdf_directory).glob("*.pdf"))
    all_pdf_data = []

    if status_callback:
        status_callback(f"Found {len(pdf_paths)} PDF file(s) to process...")
    else:
        print("\nStarting PDF processing and compression...")
    
    total_pdfs = len(pdf_paths)
    for pdf_idx, pdf_path in enumerate(pdf_paths):
        if status_callback:
            status_callback(f"Processing PDF {pdf_idx + 1}/{total_pdfs}: {pdf_path.name}")
        
        base64_pngs = pdf_to_compressed_base64_pngs(pdf_path, progress_callback=progress_callback)
        for i, base64_png in enumerate(base64_pngs):
            page_num = i + 1
            embedding = generate_mock_embedding(base64_png)
            all_pdf_data.append(
                (str(pdf_path.name), page_num, base64_png, embedding)
            )

    if not all_pdf_data:
        if status_callback:
            status_callback("No PDF data found to process.")
        else:
            print("No PDF data found to process.")
        return 0

    if status_callback:
        status_callback(f"Processing complete. {len(all_pdf_data)} pages collected.")
        status_callback("Inserting data into SQLite (duplicates will be ignored)...")
    else:
        print(f"\nProcessing complete. {len(all_pdf_data)} pages collected.")
        print("Inserting data into SQLite (duplicates will be ignored)...")
    
    cur = con.cursor()
    # <-- 2. USE 'INSERT OR IGNORE' TO PREVENT CRASHES ON DUPLICATES -->
    cur.executemany(
        "INSERT OR IGNORE INTO building_codes (source, page_number, image_base64, embedding) VALUES (?, ?, ?, ?)",
        all_pdf_data
    )
    
    rows_inserted = cur.rowcount
    if status_callback:
        status_callback(f"Insert operation complete. {rows_inserted} new rows were inserted.")
    else:
        print(f"Insert operation complete. {rows_inserted} new rows were inserted.")
    
    con.commit()
    return rows_inserted

def verify_data(con: sqlite3.Connection):
    """Verifies the inserted data and prints a sample."""
    cur = con.cursor()
    record_count = cur.execute("SELECT COUNT(*) FROM building_codes").fetchone()[0]
    print(f"\nTotal records in table: {record_count}")

    if record_count > 0:
        print("\n--- Sample of Inserted Data ---")
        results = cur.execute("""
            SELECT 
                source, 
                page_number, 
                SUBSTR(image_base64, 1, 30) AS base64_preview, 
                LENGTH(image_base64) AS compressed_str_len
            FROM building_codes 
            LIMIT 5
        """).fetchall()
        result_df = pd.DataFrame(results, columns=['source', 'page_number', 'base64_preview', 'compressed_str_len'])
        print(result_df)
    else:
        print("Table is empty.")


if __name__ == '__main__':
    DB_FILE = "embeddings_building_codes.sqlite3"
    PDF_DIR = "building_codes/"

    connection = setup_database(DB_FILE)
    
    # --- 3. DEMONSTRATE DUPLICATE HANDLING ---
    print("\n--- FIRST RUN: Inserting initial data ---")
    process_and_insert_data(connection, PDF_DIR)
    verify_data(connection)
    
    print("\n\n--- SECOND RUN: Attempting to insert the same data again ---")
    process_and_insert_data(connection, PDF_DIR)
    verify_data(connection)
    print("\nAs shown above, the total record count did not change on the second run.")
    
    connection.close()
    print("\nSQLite connection closed.")