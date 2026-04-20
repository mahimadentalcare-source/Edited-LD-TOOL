import fitz  # PyMuPDF
import os
from PIL import Image
import io
import re
from Bio import Entrez
from Bio import Medline

def extract_text_and_images(pdf_paths, output_dir):
    """
    Extracts text and images from a list of PDF files.
    """
    full_text = ""
    images = []

    for pdf_path in pdf_paths:
        try:
            doc = fitz.open(pdf_path)
            
            # Extract Text
            for page_num, page in enumerate(doc):
                full_text += page.get_text() + "\n"
                
                # Extract Images
                image_list = page.get_images(full=True)
                for img_index, img in enumerate(image_list):
                    xref = img[0]
                    base_image = doc.extract_image(xref)
                    image_bytes = base_image["image"]
                    image_ext = base_image["ext"]
                    
                    image_filename = f"{os.path.basename(pdf_path)}_p{page_num}_i{img_index}.{image_ext}"
                    image_filepath = os.path.join(output_dir, image_filename)
                    
                    with open(image_filepath, "wb") as img_file:
                        img_file.write(image_bytes)
                    
                    # Verify if it's a valid image and large enough to be useful (skip icons/lines)
                    try:
                        with Image.open(image_filepath) as pil_img:
                            width, height = pil_img.size
                            if width > 100 and height > 100:  # Simple filter for small icons
                                images.append({
                                    "path": image_filepath,
                                    "page": page_num,
                                    "source": os.path.basename(pdf_path)
                                })
                    except:
                        pass # Skip invalid images

            doc.close()
        except Exception as e:
            print(f"Error processing {pdf_path}: {e}")

    return {"text": full_text, "images": images}

def add_markdown_table_to_docx(doc, table_text):
    """
    Parses a Markdown table and adds it to the python-docx Document.
    """
    # Simple parser for standard markdown tables
    lines = df_lines = table_text.strip().split('\n')
    lines = [line.strip() for line in lines if line.strip()]
    
    if len(lines) < 2: return # Not enough content
    
    # Extract headers
    # Assumes format: | Col 1 | Col 2 | ...
    headers = [c.strip() for c in lines[0].strip('|').split('|')]
    
    # Check if second line is separator
    start_row = 1
    if '---' in lines[1]:
        start_row = 2
        
    # Create Table
    try:
        table = doc.add_table(rows=1, cols=len(headers))
        table.style = 'Table Grid'
        
        # Populate Header
        hdr_cells = table.rows[0].cells
        for i, header in enumerate(headers):
            if i < len(hdr_cells):
                hdr_cells[i].text = header
                # Bold Header
                for paragraph in hdr_cells[i].paragraphs:
                    for run in paragraph.runs:
                        run.font.bold = True
        
        # Populate Rows
        for line in lines[start_row:]:
            if not line.strip('|'): continue
            
            row_cells = table.add_row().cells
            cells = [c.strip() for c in line.strip('|').split('|')]
            
            for i, cell in enumerate(cells):
                if i < len(row_cells):
                    row_cells[i].text = cell
                    
    except Exception as e:
        doc.add_paragraph(f"[Error rendering table: {e}]")
        doc.add_paragraph(table_text) # Fallback to text

def add_markdown_content(doc, text):
    """
    Parses markdown text (headings, bullets, bold) and adds to docx.
    """
    lines = text.splitlines()
    for line in lines:
        stripped = line.strip()
        if not stripped: continue
        
        # 1. CLEANING: Remove common LLM artifacts like stray leading symbols or horizontal rules
        # Horizontal rules or repetitive dots/lines: ---, ***, ===, etc. (2 or more symbols)
        if re.match(r'^[ \-*\u2022\u2013\u2014._~=]{2,}$', stripped):
            continue
            
        # 2. HEADINGS
        if stripped.startswith('#'):
            hashes = len(stripped.split(' ')[0])
            content = stripped.lstrip('#').strip()
            # Absolute clean markings in headings: no **, no --, no stray symbols at start
            content = re.sub(r'[\*\-_~`]+', '', content).strip()
            try:
                doc.add_heading(content, level=min(hashes, 3))
            except:
                doc.add_heading(content, level=1)
            continue
            
        # 3. BULLETS / LISTS
        style = None 
        # Detect standard markdown bullets (Must have space after to be a real list)
        if stripped.startswith('* ') or stripped.startswith('- ') or stripped.startswith('\u2022 '):
            style = 'List Bullet'
            stripped = stripped[2:].strip()
        # Detect numeric lists
        elif re.match(r'^\d+\.', stripped):
            style = 'List Number'
            stripped = re.sub(r'^\d+\.', '', stripped).strip()
        else:
            # IT'S A NARRATIVE PARAGRAPH: Aggressively strip any symbols the AI hallucinated at the start
            # This handles cases like "-Paragraph text" or "*Paragraph text" or just "."
            stripped = re.sub(r'^[ \-*\u2022\u2013\u2014._]+', '', stripped).strip()

        if not stripped: continue
        
        p = doc.add_paragraph(style=style)
        
        # 4. INLINE FORMATTING: Parse Bold (**text**)
        # Using a more robust regex for mixed content
        parts = re.split(r'(\*\*.*?\*\*)', stripped)
        for part in parts:
            if part.startswith('**') and part.endswith('**'):
                run = p.add_run(part[2:-2])
                run.bold = True
            else:
                p.add_run(part)

def search_pubmed(query, max_results=50):
    """
    Searches PubMed for articles matching the query.
    Returns a list of dictionaries with Title, Abstract, Authors, Journal, Year, and Link.
    """
    Entrez.email = "dental.research.tool@example.com"  # Required by NCBI (using generic)
    
    try:
        # 1. Search for IDs
        # We try to find free full text first, but if that's too restrictive, 
        # the user just wants "available on the net" (indexed).
        # However, to be safe and "wow" the user, let's stick to free full text OR just generally indexed.
        # User said: "available on the net... whatever indexing it is". 
        # Let's search widely but sort by relevance.
        
        # NOTE: Removing [sb] filter to get MORE results, as long as they are real.
        # But user prefers "available". Let's try to get a mix or just standard search.
        # Standard search is better for quantity (70 refs).
        
        handle = Entrez.esearch(db="pubmed", term=query, retmax=max_results, sort="relevance")
        record = Entrez.read(handle)
        handle.close()
        
        id_list = record["IdList"]
        if not id_list:
            return []
            
        # 2. Fetch Details via Medline
        # Fetch effectively in batch
        handle = Entrez.efetch(db="pubmed", id=",".join(id_list), rettype="medline", retmode="text")
        records = Medline.parse(handle)
        
        results = []
        for r in records:
            title = r.get("TI", "No Title")
            abstract = r.get("AB", "No Abstract Available.")
            authors = r.get("AU", ["Unknown Author"])
            source = r.get("SO", "Unknown Source")
            pmid = r.get("PMID", "")
            dp = r.get("DP", "n.d.")
            year = dp.split()[0] if dp else "n.d."
            
            # Format Authors (First 3 et al)
            if len(authors) > 3:
                auth_str = f"{', '.join(authors[:3])} et al."
            else:
                auth_str = ", ".join(authors)
                
            # Construct a reliable link
            link = f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"
            
            results.append({
                "title": title,
                "abstract": abstract,
                "authors": auth_str,
                "journal": source,
                "year": year,
                "citation": f"{auth_str} ({year})", 
                "full_citation": f"{auth_str} ({year}). {title}. {source}.",
                "link": link
            })
        
        handle.close()
        return results
        
    except Exception as e:
        print(f"PubMed Search Error: {e}")
        return []
