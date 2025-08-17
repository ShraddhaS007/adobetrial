# sectionizer.py

import fitz  # PyMuPDF
import re
from collections import Counter, defaultdict
from extractor import PDFOutlineExtractor   # Import your 1A extractor

class DocumentSectionizer:
    """
    Splits a PDF into logical sections based on headings extracted by PDFOutlineExtractor.
    Each section includes: title, page number, and extracted text content.
    """

    def __init__(self, pdf_path: str):
        self.doc = fitz.open(pdf_path)
        # Get outline from PDFOutlineExtractor (handles empty cases too)
        outline_data = PDFOutlineExtractor(pdf_path).get_outline()
        self.outline = outline_data.get('outline', [])

    def get_sections(self) -> list:
        sections = []
        for i, heading in enumerate(self.outline):
            if 'bbox' not in heading or not heading['bbox']:
                continue

            start_page = heading['page_num'] - 1
            start_y = heading['bbox'][3]  # start below the heading

            # Find the next heading (to know where this section ends)
            next_heading = None
            for j in range(i + 1, len(self.outline)):
                if 'bbox' in self.outline[j] and self.outline[j]['bbox']:
                    next_heading = self.outline[j]
                    break

            if next_heading:
                end_page = next_heading['page_num'] - 1
                end_y = next_heading['bbox'][1]
            else:
                end_page = len(self.doc) - 1
                end_y = self.doc[end_page].rect.height

            # Extract text from between start and end
            content = ""
            for page_num in range(start_page, end_page + 1):
                page = self.doc[page_num]
                clip_y_start = start_y if page_num == start_page else 0
                clip_y_end = end_y if page_num == end_page else page.rect.height
                if clip_y_start < clip_y_end:
                    clip_rect = fitz.Rect(0, clip_y_start, page.rect.width, clip_y_end)
                    content += page.get_text(clip=clip_rect)

            # Clean text
            cleaned_content = re.sub(r'(\w)-\n(\w)', r'\1\2', content)  # fix hyphenation
            cleaned_content = re.sub(r'\s*\n\s*', ' ', cleaned_content)
            cleaned_content = ' '.join(cleaned_content.split())

            sections.append({
                "section_title": heading['text'],
                "page_number": heading['page_num'],
                "content": f"{heading['text']}. {cleaned_content}"
            })

        return sections
