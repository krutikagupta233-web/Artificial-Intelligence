import os
import tempfile
from typing import List
import logging

import pypdf
import pandas as pd
from docx import Document as DocxDocument

# ✅ NEW LangChain imports (modular architecture)
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DocumentProcessor:

    def __init__(self):
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )

    # --------------------------------------------------
    # PDF
    # --------------------------------------------------

    def process_pdf(self, file_path: str) -> List[Document]:
        documents = []

        try:
            with open(file_path, "rb") as file:
                pdf_reader = pypdf.PdfReader(file)

                text = ""
                for _, page in enumerate(pdf_reader.pages):
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text + "\n"

                doc = Document(
                    page_content=text,
                    metadata={
                        "source": os.path.basename(file_path),
                        "type": "pdf"
                    }
                )

                documents.append(doc)
                logger.info(f"Successfully processed PDF: {file_path}")

        except Exception as e:
            logger.error(f"Error processing PDF {file_path}: {str(e)}")

        return documents

    # --------------------------------------------------
    # DOCX
    # --------------------------------------------------

    def process_docx(self, file_path: str) -> List[Document]:
        documents = []

        try:
            docx = DocxDocument(file_path)

            text = ""
            for paragraph in docx.paragraphs:
                text += paragraph.text + "\n"

            doc = Document(
                page_content=text,
                metadata={
                    "source": os.path.basename(file_path),
                    "type": "docx"
                }
            )

            documents.append(doc)
            logger.info(f"Successfully processed DOCX: {file_path}")

        except Exception as e:
            logger.error(f"Error processing DOCX {file_path}: {str(e)}")

        return documents

    # --------------------------------------------------
    # EXCEL
    # --------------------------------------------------

    def process_excel(self, file_path: str) -> List[Document]:
        documents = []

        try:
            df_dict = pd.read_excel(file_path, sheet_name=None)

            for sheet_name, df in df_dict.items():
                text = f"Sheet: {sheet_name}\n"
                text += df.to_string(index=False)

                doc = Document(
                    page_content=text,
                    metadata={
                        "source": os.path.basename(file_path),
                        "type": "excel",
                        "sheet": sheet_name
                    }
                )

                documents.append(doc)

            logger.info(f"Successfully processed Excel: {file_path}")

        except Exception as e:
            logger.error(f"Error processing Excel {file_path}: {str(e)}")

        return documents

    # --------------------------------------------------
    # Generic Processor
    # --------------------------------------------------

    def process_file(self, file_path: str) -> List[Document]:

        file_extension = os.path.splitext(file_path)[1].lower()

        if file_extension == ".pdf":
            documents = self.process_pdf(file_path)

        elif file_extension == ".docx":
            documents = self.process_docx(file_path)

        elif file_extension in [".xlsx", ".xls"]:
            documents = self.process_excel(file_path)

        else:
            raise ValueError(f"Unsupported file type: {file_extension}")

        if documents:
            split_docs = self.text_splitter.split_documents(documents)
            logger.info(
                f"Split {len(documents)} documents into {len(split_docs)} chunks"
            )
            return split_docs

        return []

    # --------------------------------------------------
    # FastAPI Upload Handler
    # --------------------------------------------------

    def process_uploaded_file(self, uploaded_file) -> List[Document]:

        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=os.path.splitext(uploaded_file.filename)[1]
        ) as tmp_file:

            content = uploaded_file.file.read()
            tmp_file.write(content)
            tmp_file_path = tmp_file.name

        try:
            documents = self.process_file(tmp_file_path)
            return documents

        finally:
            os.unlink(tmp_file_path)