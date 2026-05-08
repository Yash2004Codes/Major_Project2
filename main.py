"""
terminal — Terminal CLI
================================================
A fully terminal-based RAG (Retrieval-Augmented Generation) application.

Usage:
  python main.py                    # interactive REPL
  python main.py --pdf path/to.pdf  # load a PDF then enter REPL

Commands inside the REPL:
  /load <path>    — load & ingest a PDF file
  /list           — list all ingested documents
  /clear          — clear conversation memory
  /reset          — delete entire Qdrant collection
  /help           — show this help
  /quit or /exit  — exit
"""

import os
import sys
import time
import logging
import argparse
import textwrap

# Force UTF-8 for Windows terminals
if sys.stdout.encoding != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8')

from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
load_dotenv()

# ── Suppress noisy library logs ───────────────────────────────────────────────
logging.basicConfig(level=logging.WARNING)
for lib in ("httpx", "httpcore", "qdrant_client", "google", "urllib3"):
    logging.getLogger(lib).setLevel(logging.ERROR)

# ── ANSI colour helpers ───────────────────────────────────────────────────────
RESET   = "\033[0m"
BOLD    = "\033[1m"
DIM     = "\033[2m"

CYAN    = "\033[96m"
GREEN   = "\033[92m"
YELLOW  = "\033[93m"
RED     = "\033[91m"
MAGENTA = "\033[95m"
BLUE    = "\033[94m"
WHITE   = "\033[97m"
GREY    = "\033[90m"

def c(text: str, colour: str) -> str:
    return f"{colour}{text}{RESET}"

def banner():
    print()
    print(c("╔══════════════════════════════════════════════════════════╗", CYAN))
    print(c("║", CYAN) + c("   🎓  terminal  —  Your AI Study Tutor (CLI)            ", BOLD + WHITE) + c("║", CYAN))
    print(c("║", CYAN) + c("      LangChain · Qdrant · Google Gemini                 ", DIM + GREY) + c("║", CYAN))
    print(c("╚══════════════════════════════════════════════════════════╝", CYAN))
    print()

def section(title: str):
    print(c(f"\n─── {title} ", BLUE) + c("─" * max(0, 56 - len(title)), GREY))

def info(msg: str):
    print(c("  ℹ ", CYAN) + msg)

def success(msg: str):
    print(c("  ✔ ", GREEN) + msg)

def warn(msg: str):
    print(c("  ⚠ ", YELLOW) + msg)

def error(msg: str):
    print(c("  ✖ ", RED) + msg)

def spinner_dots(label: str):
    """Context manager: print animated dots while work happens."""
    import threading

    class _Spin:
        def __init__(self):
            self._stop = False
            self._t = None

        def _run(self):
            frames = ["⠋","⠙","⠹","⠸","⠼","⠴","⠦","⠧","⠇","⠏"]
            i = 0
            while not self._stop:
                sys.stdout.write(f"\r  {c(frames[i % len(frames)], CYAN)}  {label}   ")
                sys.stdout.flush()
                time.sleep(0.1)
                i += 1
            sys.stdout.write("\r" + " " * (len(label) + 12) + "\r")
            sys.stdout.flush()

        def __enter__(self):
            self._t = threading.Thread(target=self._run, daemon=True)
            self._t.start()
            return self

        def __exit__(self, *_):
            self._stop = True
            self._t.join()

    return _Spin()


# ── Component bootstrap ───────────────────────────────────────────────────────

def load_config() -> dict:
    return {
        # Use paid key if available (no free-tier rate limits), fallback to free key
        "google_api_key":  os.getenv("GEMINI_PAID_API_KEY") or os.getenv("GOOGLE_API_KEY", ""),
        "qdrant_url":      os.getenv("QDRANT_URL", ""),          # Cloud URL (takes priority)
        "qdrant_api_key":  os.getenv("QDRANT_API_KEY", ""),     # Cloud API key
        "qdrant_host":     os.getenv("QDRANT_HOST", "localhost"),# Fallback: local host
        "qdrant_port":     int(os.getenv("QDRANT_PORT", "6333")),# Fallback: local port
        "collection":      os.getenv("QDRANT_COLLECTION", "terminal"),
        "model":           os.getenv("GEMINI_MODEL", "gemini-2.5-flash-lite"),  # cheapest 2.5 model
        "chunk_size":      int(os.getenv("CHUNK_SIZE", "1000")),
        "chunk_overlap":   int(os.getenv("CHUNK_OVERLAP", "200")),
        "top_k":           int(os.getenv("TOP_K", "5")),
        "score_threshold": float(os.getenv("SCORE_THRESHOLD", "0.35")),
        "temperature":     float(os.getenv("TEMPERATURE", "0.1")),
        "use_local":       os.getenv("USE_LOCAL_MODEL", "false").lower() == "true",
        "local_base":      os.getenv("LOCAL_BASE_MODEL", "TinyLlama/TinyLlama-1.1B-Chat-v1.0"),
        "local_adapter":   os.getenv("LOCAL_ADAPTER", "rohit21789/OS-tutor"),
    }


def init_components(cfg: dict):
    """Instantiate all backend components. Returns (qdrant_store, embeddings, processor)."""
    from rag.document_processor import DocumentProcessor
    from rag.embeddings import LocalEmbeddings
    from rag.vector_store import QdrantStore

    processor = DocumentProcessor(
        chunk_size=cfg["chunk_size"],
        chunk_overlap=cfg["chunk_overlap"],
    )
    embeddings = LocalEmbeddings()

    # Prefer cloud URL if set, otherwise fall back to local host:port
    qdrant_store = QdrantStore(
        host=cfg["qdrant_host"],
        port=cfg["qdrant_port"],
        collection_name=cfg["collection"],
        embedding_dim=embeddings.get_embedding_dimension(),
        url=cfg["qdrant_url"] or None,
        api_key=cfg["qdrant_api_key"] or None,
    )
    return qdrant_store, embeddings, processor


def build_qa_chain(cfg: dict, qdrant_store, embeddings):
    """Build a fresh QA chain from the current vector store state."""
    from rag.qa_chain import terminalChain

    query_emb = embeddings.get_query_embeddings_instance()
    vector_store = qdrant_store.get_vector_store(query_emb)
    retriever = vector_store.as_retriever(
        search_type="similarity_score_threshold",
        search_kwargs={
            "k": cfg["top_k"],
            "score_threshold": cfg["score_threshold"],
        },
    )
    chain = terminalChain(
        api_key=cfg["google_api_key"],
        retriever=retriever,
        model_name=cfg["model"],
        temperature=cfg["temperature"],
        use_local=cfg["use_local"],
        local_base_model=cfg["local_base"],
        local_adapter=cfg["local_adapter"],
    )
    return chain


# ── PDF ingestion ─────────────────────────────────────────────────────────────

def ingest_pdf(pdf_path: str, cfg: dict, qdrant_store, embeddings, processor) -> bool:
    """Load, chunk, embed and store a PDF. Returns True on success."""
    path = Path(pdf_path)
    if not path.exists():
        error(f"File not found: {pdf_path}")
        return False
    if path.suffix.lower() != ".pdf":
        error(f"Not a PDF file: {pdf_path}")
        return False

    section(f"Ingesting  {path.name}")

    with spinner_dots(f"Reading & chunking  {path.name}"):
        result = processor.process_pdf_path(str(path))

    total_pages = result["total_pages"]
    text_pages  = result["text_pages"]
    chunks      = result["total_chunks"]
    chars       = result["extracted_chars"]
    fhash       = result["file_hash"]

    info(f"Pages: {c(str(total_pages), YELLOW)}  "
         f"Text pages: {c(str(text_pages), YELLOW)}  "
         f"Chunks: {c(str(chunks), YELLOW)}  "
         f"Characters: {c(str(chars), YELLOW)}")

    # ── Guard: no extractable text ──────────────────────────────────────────
    if chunks == 0:
        error(f"No text could be extracted from  {path.name}")
        if text_pages == 0:
            warn("All pages appear to be images (scanned PDF).")
            warn("Please use a text-based PDF, or run it through an OCR tool first.")
            warn("Free option: https://www.ilovepdf.com/ocr-pdf")
        else:
            warn(f"Extracted {chars} characters across {text_pages} page(s) "
                 "— content may be too short to chunk.")
            warn("Try a larger document or reduce CHUNK_SIZE in .env")
        return False

    # ── Deduplication ────────────────────────────────────────────────────────
    if qdrant_store.document_exists(fhash):
        warn(f"{path.name} is already in the knowledge base — skipping.")
        return True

    with spinner_dots(f"Embedding {chunks} chunks locally via HuggingFace …"):
        qdrant_store.add_documents(result["chunks"], embeddings.embeddings)

    success(f"Ingested {c(path.name, GREEN)}  →  {chunks} vectors stored in Qdrant.")
    return True


# ── Help text ─────────────────────────────────────────────────────────────────

HELP_TEXT = f"""
{c('Available commands', BOLD + CYAN)}

  {c('/load <path>', YELLOW)}   Load and ingest a PDF file into the knowledge base
  {c('/list', YELLOW)}          List all documents currently in the knowledge base
  {c('/clear', YELLOW)}         Clear conversation memory (start fresh context)
  {c('/reset', YELLOW)}         Delete the entire Qdrant collection (removes all PDFs)
  {c('/model <name>', YELLOW)}  Switch Gemini model (or type 'local' for fine-tuned LLM)
  {c('/help', YELLOW)}          Show this help message
  {c('/quit', YELLOW)}          Exit terminal

{c('Just type any question', BOLD + WHITE)} to query your loaded documents.
"""

# ── REPL ──────────────────────────────────────────────────────────────────────

def run_repl(cfg: dict, preload_pdfs: list):
    banner()

    # Validate API key (only if not using local model)
    if not cfg["use_local"]:
        if not cfg["google_api_key"] or cfg["google_api_key"].startswith("your_"):
            error("GOOGLE_API_KEY is not set. Add it to your .env file or environment.")
            error("Get a free key at: https://aistudio.google.com/app/apikey")
            sys.exit(1)

    section("Connecting to Qdrant")
    qdrant_target = cfg["qdrant_url"] or f"{cfg['qdrant_host']}:{cfg['qdrant_port']}"
    with spinner_dots(f"Connecting to {qdrant_target} …"):
        try:
            qdrant_store, embeddings, processor = init_components(cfg)
        except Exception as e:
            error(f"Could not connect to Qdrant: {e}")
            if cfg["qdrant_url"]:
                error("Check your QDRANT_URL and QDRANT_API_KEY in .env")
            else:
                error("Make sure Qdrant is running (docker run -p 6333:6333 qdrant/qdrant)")
            sys.exit(1)

    model_display = "Local Fine-Tuned" if cfg["use_local"] else cfg["model"]
    success(f"Qdrant connected  —  collection: {c(cfg['collection'], YELLOW)}")
    info(f"Model: {c(model_display, MAGENTA)}   Chunk size: {cfg['chunk_size']}   Top-K: {cfg['top_k']}")

    # Pre-load any PDFs passed via CLI
    for pdf_path in preload_pdfs:
        ingest_pdf(pdf_path, cfg, qdrant_store, embeddings, processor)

    # Build QA chain if there are documents
    qa_chain = None
    docs = qdrant_store.list_ingested_documents()
    if docs:
        section("Building QA Chain")
        with spinner_dots("Initialising retriever + Gemini chain …"):
            qa_chain = build_qa_chain(cfg, qdrant_store, embeddings)
        success(f"Ready — {len(docs)} document(s) in knowledge base.")
        for d in docs:
            info(f"  {c('📄', WHITE)} {d}")
    else:
        warn("No documents loaded yet.  Use  /load <path.pdf>  to add one.")

    print()
    print(c("Type /help for available commands, /quit to exit.", DIM + GREY))
    print()

    query_count = 0

    while True:
        try:
            user_input = input(c("You ▶ ", BOLD + GREEN)).strip()
        except (EOFError, KeyboardInterrupt):
            print()
            success("Goodbye! 👋")
            break

        if not user_input:
            continue

        # ── slash commands ──────────────────────────────────────────────────
        cmd, _, args = user_input.partition(" ")
        cmd = cmd.lower()

        if cmd in ("/quit", "/exit", "/q"):
            success("Goodbye! 👋")
            break

        elif cmd == "/help":
            print(HELP_TEXT)

        elif cmd == "/list":
            docs = qdrant_store.list_ingested_documents()
            if docs:
                section("Knowledge Base")
                for d in docs:
                    info(f"📄 {d}")
                col_info = qdrant_store.get_collection_info()
                info(f"Total vectors: {c(str(col_info.get('points_count', '?')), YELLOW)}")
            else:
                warn("Knowledge base is empty. Use /load <path.pdf> to add documents.")

        elif cmd == "/load":
            pdf_path = args.strip().strip('"').strip("'")
            if not pdf_path:
                error("Usage: /load <path/to/file.pdf>")
            else:
                ok = ingest_pdf(pdf_path, cfg, qdrant_store, embeddings, processor)
                if ok:
                    section("Rebuilding QA Chain")
                    with spinner_dots("Updating retriever …"):
                        qa_chain = build_qa_chain(cfg, qdrant_store, embeddings)
                    success("QA chain updated. You can now query the new document.")

        elif cmd == "/clear":
            if qa_chain:
                qa_chain.clear_memory()
                success("Conversation memory cleared.")
            else:
                warn("No active conversation to clear.")

        elif cmd == "/reset":
            confirm = input(
                c("  ⚠  This will delete ALL vectors. Type ", YELLOW)
                + c("yes", BOLD + RED)
                + c(" to confirm: ", YELLOW)
            ).strip().lower()
            if confirm == "yes":
                with spinner_dots("Deleting collection …"):
                    qdrant_store.delete_collection()
                qa_chain = None
                success("Collection deleted. Use /load to add new documents.")
            else:
                info("Reset cancelled.")

        elif cmd == "/model":
            new_model = args.strip().lower()
            if not new_model:
                curr = "local" if cfg["use_local"] else cfg["model"]
                info(f"Current model: {c(curr, MAGENTA)}")
                info("Available: local, gemini-2.5-flash, gemini-2.0-flash, gemini-1.5-pro, gemini-1.5-flash")
            else:
                if new_model == "local":
                    cfg["use_local"] = True
                else:
                    cfg["use_local"] = False
                    cfg["model"] = new_model
                
                if qa_chain:
                    with spinner_dots(f"Switching to {new_model} …"):
                        qa_chain = build_qa_chain(cfg, qdrant_store, embeddings)
                success(f"Model switched to: {c(new_model, MAGENTA)}")

        elif cmd.startswith("/"):
            warn(f"Unknown command: {cmd}   (type /help for commands)")

        # ── normal question ─────────────────────────────────────────────────
        else:
            question = user_input
            if qa_chain is None:
                warn("No documents loaded. Use /load <path.pdf> first.")
                continue

            query_count += 1
            section(f"Query #{query_count}")

            t_start = time.perf_counter()
            with spinner_dots("Searching Qdrant + generating answer …"):
                response = qa_chain.ask(question)
            elapsed = time.perf_counter() - t_start

            answer = response["answer"]
            source_docs = response["source_documents"]

            # ── Answer ──
            print()
            print(c("  Tutor ▶", BOLD + CYAN))
            print()
            # Wrap answer at 80 chars with indent
            wrapped = textwrap.fill(answer, width=76, initial_indent="    ", subsequent_indent="    ")
            print(c(wrapped, WHITE))
            print()

            # ── Sources ──
            if source_docs:
                print(c("  📚 Sources", BOLD + MAGENTA))
                from rag.qa_chain import terminalChain
                print(c(terminalChain.format_source_references(source_docs), DIM + GREY))

            print()
            print(c(f"  ⚡ {elapsed:.2f}s", DIM + GREY))
            print()


# ── Entry Point ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="terminal — Terminal RAG with LangChain, Qdrant & Gemini",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent("""
        Examples:
          python main.py
          python main.py --pdf report.pdf
          python main.py --pdf doc1.pdf --pdf doc2.pdf
          python main.py --model gemini-1.5-pro --top-k 8
        """),
    )
    parser.add_argument("--pdf",          action="append", default=[], metavar="FILE",
                        help="PDF file(s) to load on startup (can repeat)")
    parser.add_argument("--model",        default=None,    metavar="NAME",
                        help="Gemini model name (default: gemini-2.5-flash)")
    parser.add_argument("--top-k",        type=int, default=None, metavar="N",
                        help="Number of context chunks to retrieve (default: 5)")
    parser.add_argument("--collection",   default=None,    metavar="NAME",
                        help="Qdrant collection name (default: terminal)")
    parser.add_argument("--temperature",  type=float, default=None, metavar="T",
                        help="LLM temperature 0.0–1.0 (default: 0.1)")
    parser.add_argument("--local",        action="store_true",
                        help="Use the local fine-tuned model instead of Gemini")

    args = parser.parse_args()

    cfg = load_config()
    if args.model:       cfg["model"] = args.model
    if args.top_k:       cfg["top_k"] = args.top_k
    if args.collection:  cfg["collection"] = args.collection
    if args.temperature is not None: cfg["temperature"] = args.temperature
    if args.local:       cfg["use_local"] = True

    run_repl(cfg, preload_pdfs=args.pdf)


if __name__ == "__main__":
    main()
