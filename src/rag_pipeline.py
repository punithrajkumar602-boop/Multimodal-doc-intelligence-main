"""
Unified RAG pipeline: combines native text, OCR'd scanned pages, and
extracted tables into one FAISS index for retrieval. Images/charts are
handled separately via vision_qa.py rather than embedded, since they
need direct visual understanding, not text-similarity retrieval.
"""
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.docstore.document import Document
from langchain_groq import ChatGroq
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

from src.config import GROQ_API_KEY, LLM_MODEL, EMBEDDING_MODEL, CHUNK_SIZE, CHUNK_OVERLAP, TOP_K
from src.pdf_parser import parse_pdf
from src.ocr_engine import ocr_scanned_pages
from src.table_extractor import extract_tables

PROMPT_TEMPLATE = """You are a helpful assistant answering questions based only on the provided context,
which may include regular text, OCR'd scanned page content, and markdown-formatted tables.
If the answer is not contained in the context, say "I don't have enough information to answer that."

Context:
{context}

Question: {question}

Answer:"""


class MultiModalRAGPipeline:
    def __init__(self, pdf_path: str):
        self.pdf_path = pdf_path
        self.embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
        self.parsed = None
        self.vectorstore = None
        self.qa_chain = None
        self._build()

    def _build(self):
        print("Parsing PDF (classifying pages as text/scanned)...")
        self.parsed = parse_pdf(self.pdf_path)

        documents = []

        # 1. Native text pages
        for page in self.parsed["text_pages"]:
            documents.append(Document(
                page_content=page["text"],
                metadata={"page_num": page["page_num"], "source_type": "text"},
            ))

        # 2. OCR'd scanned pages
        if self.parsed["scanned_pages"]:
            print(f"Running OCR on {len(self.parsed['scanned_pages'])} scanned page(s)...")
            ocr_results = ocr_scanned_pages(self.parsed["scanned_pages"])
            for r in ocr_results:
                if r["text"]:
                    documents.append(Document(
                        page_content=r["text"],
                        metadata={"page_num": r["page_num"], "source_type": "ocr"},
                    ))

        # 3. Tables (as markdown, structure preserved)
        print("Extracting tables...")
        tables = extract_tables(self.pdf_path)
        for t in tables:
            if t["markdown"]:
                documents.append(Document(
                    page_content=t["markdown"],
                    metadata={"page_num": t["page_num"], "source_type": "table"},
                ))

        if not documents:
            raise ValueError("No extractable content found in this PDF (no text, OCR, or tables).")

        splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
        chunks = splitter.split_documents(documents)

        self.vectorstore = FAISS.from_documents(chunks, self.embeddings)

        llm = ChatGroq(groq_api_key=GROQ_API_KEY, model_name=LLM_MODEL, temperature=0)
        prompt = PromptTemplate(template=PROMPT_TEMPLATE, input_variables=["context", "question"])

        self.qa_chain = RetrievalQA.from_chain_type(
            llm=llm,
            retriever=self.vectorstore.as_retriever(search_kwargs={"k": TOP_K}),
            chain_type_kwargs={"prompt": prompt},
            return_source_documents=True,
        )

    def query(self, question: str) -> dict:
        result = self.qa_chain.invoke({"query": question})
        sources = [
            {"page_num": doc.metadata.get("page_num"), "source_type": doc.metadata.get("source_type")}
            for doc in result["source_documents"]
        ]
        return {
            "question": question,
            "answer": result["result"],
            "sources": sources,
        }

    def get_page_images(self) -> list:
        """Returns embedded images extracted from the PDF, for the vision-QA UI."""
        return self.parsed["page_images"] if self.parsed else []
