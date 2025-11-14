import streamlit as st
import sqlite3
from pathlib import Path
import tempfile
import os
import pdf2images
from pdf2images import (
    setup_database,
    decompress_base64_to_pillow,
    pdf_to_compressed_base64_pngs,
    generate_mock_embedding,
    adapt_array,
    convert_array
)
import pandas as pd
import fitz

# Register NumPy array converters for SQLite
sqlite3.register_adapter(pdf2images.np.ndarray, adapt_array)
sqlite3.register_converter("array", convert_array)

# Page configuration
st.set_page_config(
    page_title="PDF to Images Processor",
    page_icon="📄",
    layout="wide"
)

# Initialize session state
if 'processing_complete' not in st.session_state:
    st.session_state.processing_complete = False
if 'db_connection' not in st.session_state:
    st.session_state.db_connection = None
if 'processing_status' not in st.session_state:
    st.session_state.processing_status = ""

# Database path
DB_FILE = "embeddings_building_codes.sqlite3"

# Sidebar for processing
with st.sidebar:
    st.header("⚙️ Processing Controls")
    
    # File uploader
    st.subheader("📤 Upload PDFs")
    uploaded_files = st.file_uploader(
        "Choose PDF file(s)",
        type=['pdf'],
        accept_multiple_files=True,
        help="Upload one or more PDF files to process"
    )
    
    st.divider()
    
    # Process uploaded files
    if uploaded_files:
        if st.button("🔄 Process Uploaded PDFs", type="primary", use_container_width=True):
            st.session_state.processing_complete = False
            st.session_state.processing_status = ""
            
            # Initialize database connection
            if st.session_state.db_connection is None:
                st.session_state.db_connection = setup_database(DB_FILE, drop_existing=False)
            
            # Create progress containers
            status_container = st.empty()
            progress_container = st.empty()
            progress_bar = progress_container.progress(0)
            status_text = status_container.empty()
            
            # Progress tracking
            total_pages = 0
            
            # First, count total pages
            temp_files = []
            try:
                for uploaded_file in uploaded_files:
                    # Save uploaded file temporarily
                    temp_file = tempfile.NamedTemporaryFile(delete=False, suffix='.pdf')
                    temp_file.write(uploaded_file.getvalue())
                    temp_file.close()
                    temp_files.append((temp_file.name, uploaded_file.name))
                    
                    # Count pages
                    doc = fitz.open(temp_file.name)
                    total_pages += doc.page_count
                    doc.close()
                
                status_text.text(f"Processing {len(uploaded_files)} PDF file(s) with {total_pages} total pages...")
                
                all_pdf_data = []
                pages_processed = [0]  # Use list to allow modification in nested function
                
                def update_status(message):
                    """Update status message"""
                    status_text.text(message)
                
                # Process each uploaded file
                for temp_path, original_name in temp_files:
                    update_status(f"Processing: {original_name}")
                    
                    # Create a wrapper progress callback that tracks overall progress
                    file_start_page = pages_processed[0]
                    def file_progress_callback(current, total, desc):
                        pages_processed[0] = file_start_page + current
                        if total_pages > 0:
                            progress = pages_processed[0] / total_pages
                            progress_bar.progress(progress)
                            status_text.text(f"{desc}: {current}/{total} pages (Overall: {pages_processed[0]}/{total_pages})")
                    
                    base64_pngs = pdf_to_compressed_base64_pngs(
                        temp_path, 
                        progress_callback=file_progress_callback
                    )
                    
                    for i, base64_png in enumerate(base64_pngs):
                        page_num = i + 1
                        embedding = generate_mock_embedding(base64_png)
                        all_pdf_data.append(
                            (original_name, page_num, base64_png, embedding)
                        )
                    
                    pages_processed[0] += len(base64_pngs)
                
                # Insert into database
                if all_pdf_data:
                    update_status("Inserting data into SQLite...")
                    cur = st.session_state.db_connection.cursor()
                    cur.executemany(
                        "INSERT OR IGNORE INTO building_codes (source, page_number, image_base64, embedding) VALUES (?, ?, ?, ?)",
                        all_pdf_data
                    )
                    rows_inserted = cur.rowcount
                    st.session_state.db_connection.commit()
                    
                    progress_bar.progress(1.0)
                    status_text.success(f"✅ Processing complete! {rows_inserted} new pages inserted.")
                    st.session_state.processing_complete = True
                    st.rerun()
                else:
                    status_text.error("No pages were processed.")
                    
            except Exception as e:
                status_text.error(f"❌ Error: {str(e)}")
                st.error(f"An error occurred: {str(e)}")
            finally:
                # Clean up temporary files
                for temp_path, _ in temp_files:
                    try:
                        os.unlink(temp_path)
                    except:
                        pass
    
    st.divider()
    
    if st.button("🗑️ Reset Database", use_container_width=True):
        if st.session_state.db_connection:
            st.session_state.db_connection.close()
        st.session_state.db_connection = setup_database(DB_FILE, drop_existing=True)
        st.session_state.processing_complete = False
        st.success("Database reset successfully!")
        st.rerun()

# Helper function to get database connection (creates new one if needed)
def get_db_connection():
    """Get or create a database connection."""
    try:
        if st.session_state.db_connection is None:
            st.session_state.db_connection = setup_database(DB_FILE, drop_existing=False)
        # Test the connection
        st.session_state.db_connection.execute("SELECT 1").fetchone()
        return st.session_state.db_connection
    except (sqlite3.ProgrammingError, AttributeError, RuntimeError) as e:
        # Connection is invalid (possibly thread issue), create a new one
        if st.session_state.db_connection:
            try:
                st.session_state.db_connection.close()
            except:
                pass
        st.session_state.db_connection = setup_database(DB_FILE, drop_existing=False)
        return st.session_state.db_connection

# Main content area
# Check if we have data to display
try:
    con = get_db_connection()
    cur = con.cursor()
    record_count = cur.execute("SELECT COUNT(*) FROM building_codes").fetchone()[0]
    
    if record_count > 0:
        # Filter options
        col1, col2, col3 = st.columns(3)
        with col1:
            # Get unique sources
            sources = cur.execute("SELECT DISTINCT source FROM building_codes ORDER BY source").fetchall()
            source_list = [s[0] for s in sources]
            selected_source = st.selectbox(
                "Filter by Source:",
                options=["All"] + source_list,
                index=0
            )
        
        with col2:
            # Get page range
            if selected_source == "All":
                min_max = cur.execute("SELECT MIN(page_number), MAX(page_number) FROM building_codes").fetchone()
            else:
                min_max = cur.execute(
                    "SELECT MIN(page_number), MAX(page_number) FROM building_codes WHERE source = ?",
                    (selected_source,)
                ).fetchone()
            
            min_page, max_page = min_max
            page_range = st.slider(
                "Page Range:",
                min_value=int(min_page) if min_page else 1,
                max_value=int(max_page) if max_page else 1,
                value=(int(min_page) if min_page else 1, int(max_page) if max_page else 1),
                step=1
            )
        
        with col3:
            # Grid columns selector
            grid_cols = st.selectbox(
                "Columns per row:",
                options=[2, 3, 4],
                index=1,  # Default to 3 columns
                help="Number of pages to display per row"
            )
        
        st.divider()
        
        # Build query
        if selected_source == "All":
            query = """
                SELECT source, page_number, image_base64 
                FROM building_codes 
                WHERE page_number >= ? AND page_number <= ?
                ORDER BY source, page_number
            """
            params = (page_range[0], page_range[1])
        else:
            query = """
                SELECT source, page_number, image_base64 
                FROM building_codes 
                WHERE source = ? AND page_number >= ? AND page_number <= ?
                ORDER BY page_number
            """
            params = (selected_source, page_range[0], page_range[1])
        
        # Fetch pages
        pages = cur.execute(query, params).fetchall()
        
        if pages:
            st.subheader(f"📖 Viewing {len(pages)} page(s)")
            
            # Display pages in grid layout
            for idx in range(0, len(pages), grid_cols):
                # Create columns for this row
                cols = st.columns(grid_cols)
                
                # Display pages in this row
                for col_idx, col in enumerate(cols):
                    page_idx = idx + col_idx
                    if page_idx < len(pages):
                        source, page_num, image_base64 = pages[page_idx]
                        
                        with col:
                            try:
                                # Decompress and display image
                                image = decompress_base64_to_pillow(image_base64)
                                if image:
                                    st.image(
                                        image, 
                                        use_container_width=True, 
                                        caption=f"Page {page_num}"
                                    )
                                    # Add page index below image
                                    st.caption(f"**#{page_idx + 1}/{len(pages)}**")
                                else:
                                    st.error(f"Failed to load page {page_num}")
                            except Exception as e:
                                st.error(f"Error displaying page {page_num}: {str(e)}")
                
                # Add spacing between rows
                if idx + grid_cols < len(pages):
                    st.markdown("<br>", unsafe_allow_html=True)
        else:
            st.info("No pages found matching the selected criteria.")
    
    else:
        st.info("👈 Upload PDF files using the file uploader in the sidebar to get started.")
        st.markdown("""
        ### Instructions:
        1. **Upload PDFs**: Use the file uploader in the sidebar to upload PDF files
        2. Click "🔄 Process Uploaded PDFs" to process them
        3. Wait for processing to complete
        4. View the processed pages below in order
        """)

except sqlite3.OperationalError as e:
    if "no such table" in str(e).lower():
        st.info("👈 Click 'Process PDFs' in the sidebar to initialize the database and start processing.")
    else:
        st.error(f"Database error: {str(e)}")
except (RuntimeError, sqlite3.ProgrammingError) as e:
    if "thread" in str(e).lower() or "object was created" in str(e).lower():
        # Thread issue - recreate connection and retry
        try:
            if st.session_state.db_connection:
                st.session_state.db_connection.close()
        except:
            pass
        st.session_state.db_connection = None
        st.rerun()
    else:
        st.error(f"Database error: {str(e)}")
except Exception as e:
    st.error(f"An error occurred: {str(e)}")

# Footer
st.divider()
st.markdown("---")
st.caption("PDF to Images Processor - View processed PDF pages in order")

