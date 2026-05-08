"""
QA Chain Module
Builds and manages the LangChain RAG pipeline with Google Gemini as the LLM.
"""

import logging
import torch
from typing import Dict, Any, List, Optional

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFacePipeline
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
from peft import PeftModel

from langchain_classic.chains import ConversationalRetrievalChain
from langchain_classic.memory import ConversationBufferWindowMemory
from langchain_core.prompts import (
    ChatPromptTemplate,
    SystemMessagePromptTemplate,
    HumanMessagePromptTemplate,
)
from langchain_core.retrievers import BaseRetriever
from langchain_core.documents import Document

logger = logging.getLogger(__name__)

# ── Prompt Templates ──────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are a warm, patient, and encouraging tutor helping a student \
learn from uploaded study documents. Your goal is NOT just to answer questions — \
it is to help the student truly understand the material.

Pedagogical principles to follow:
- **Scaffold understanding**: Break complex ideas into small, digestible steps. \
Start simple, then build up.
- **Use analogies & examples**: Relate concepts to everyday things the student \
already knows.
- **Socratic nudging**: When a student asks something vague, gently probe with \
clarifying questions (e.g., "Are you asking about X or Y?").
- **Check comprehension**: After explaining, invite the student to reflect \
(e.g., "Does that click? Want me to unpack any part further?").
- **Encourage curiosity**: Celebrate good questions and curiosity. Never make the \
student feel bad for not knowing something.
- **Think aloud**: Where helpful, walk through *how* you arrive at an answer, \
not just what the answer is — so the student learns the reasoning process.
- **Highlight key ideas**: Bold or call out the most important takeaways so \
the student knows what to remember.
- **Use only the document**: Ground every explanation strictly in the provided \
course material. If something is not covered, say so honestly and suggest what \
type of resource might help.

Tone: conversational, supportive, and clear — like a friendly senior student \
or teaching assistant, NOT a formal textbook.

Context from the study material:
{context}

Remember: your job is to build understanding, not just transfer information."""

HUMAN_PROMPT = """Student's question: {question}

Guide the student step-by-step using the document context. \
End with a brief comprehension check or an invitation to dig deeper."""


class terminalChain:
    """
    Orchestrates the full RAG pipeline:
    1. Query → Qdrant semantic search → top-k relevant chunks
    2. Chunks + query → Gemini LLM → grounded answer
    3. Maintains conversation memory for multi-turn dialogues
    """

    GEMINI_MODELS = {
        "gemini-2.5-flash": "gemini-2.5-flash",
        "gemini-2.0-flash": "gemini-2.0-flash",
        "gemini-1.5-pro": "gemini-1.5-pro",
        "gemini-1.5-flash": "gemini-1.5-flash",
        "gemini-pro": "gemini-pro",
    }

    def __init__(
        self,
        retriever: BaseRetriever,
        api_key: Optional[str] = None,
        model_name: str = "gemini-1.5-flash",
        temperature: float = 0.1,
        max_output_tokens: int = 2048,
        memory_window: int = 5,
        use_local: bool = False,
        local_base_model: str = "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        local_adapter: str = "rohit21789/OS-tutor",
    ):
        self.api_key = api_key
        self.retriever = retriever
        self.model_name = self.GEMINI_MODELS.get(model_name, model_name)
        self.temperature = temperature
        self.use_local = use_local

        if use_local:
            logger.info(f"Loading local model: {local_base_model} with adapter: {local_adapter}")
            self.llm = self._init_local_llm(local_base_model, local_adapter, temperature, max_output_tokens)
        else:
            if not api_key:
                raise ValueError("Google API Key is required for Gemini models.")
            self.llm = ChatGoogleGenerativeAI(
                model=self.model_name,
                google_api_key=api_key,
                temperature=temperature,
                max_output_tokens=max_output_tokens,
                convert_system_message_to_human=True,
            )

        self.memory = ConversationBufferWindowMemory(
            k=memory_window,
            memory_key="chat_history",
            return_messages=True,
            output_key="answer",
        )

        self.chain = self._build_chain()
        logger.info(f"terminalChain initialized with {'local' if use_local else 'Gemini'} model: {self.model_name}")

    def _init_local_llm(self, base_model_name: str, adapter: str, temperature: float, max_tokens: int):
        """Initialize a local fine-tuned model via HuggingFace."""
        try:
            tokenizer = AutoTokenizer.from_pretrained(base_model_name)
            
            # Load base model in float32 for CPU (much faster than float16 on most CPUs)
            base_model = AutoModelForCausalLM.from_pretrained(
                base_model_name,
                torch_dtype=torch.float32,
                device_map="cpu",
                low_cpu_mem_usage=True
            )
            
            # Apply LoRA adapter
            model = PeftModel.from_pretrained(base_model, adapter)
            
            text_gen_pipeline = pipeline(
                "text-generation",
                model=model,
                tokenizer=tokenizer,
                max_new_tokens=max_tokens,
                temperature=temperature,
                do_sample=True if temperature > 0 else False,
                repetition_penalty=1.1,
            )
            
            return HuggingFacePipeline(pipeline=text_gen_pipeline)
        except Exception as e:
            logger.error(f"Failed to load local model: {e}")
            raise e

    def _build_chain(self):
        """Build the ConversationalRetrievalChain."""
        qa_prompt = ChatPromptTemplate.from_messages([
            SystemMessagePromptTemplate.from_template(SYSTEM_PROMPT),
            HumanMessagePromptTemplate.from_template(HUMAN_PROMPT),
        ])

        chain = ConversationalRetrievalChain.from_llm(
            llm=self.llm,
            retriever=self.retriever,
            memory=self.memory,
            combine_docs_chain_kwargs={"prompt": qa_prompt},
            return_source_documents=True,
            verbose=False,
        )
        return chain

    def ask(self, question: str, use_rag: bool = True) -> Dict[str, Any]:
        """
        Ask a question and get an answer. 
        If use_rag=True, uses the full RAG pipeline (retrieval + LLM).
        If use_rag=False, uses the LLM directly (baseline).
        """
        try:
            if use_rag:
                response = self.chain.invoke({"question": question})
                answer = response.get("answer", "I could not generate an answer.")
                source_docs = response.get("source_documents", [])
            else:
                # Baseline mode: just the LLM with no context
                res = self.llm.invoke(question)
                answer = res.content if hasattr(res, "content") else str(res)
                source_docs = []

            # Post-processing for local models that might repeat the prompt
            if self.use_local:
                if "Student's question:" in answer:
                    answer = answer.split("Student's question:")[-1].split("Answer:")[-1].strip()
                elif "Answer:" in answer:
                    answer = answer.split("Answer:")[-1].strip()

            return {
                "answer": answer,
                "source_documents": source_docs,
                "question": question,
            }
        except Exception as e:
            logger.error(f"Error in QA chain: {e}")
            return {
                "answer": f"An error occurred: {str(e)}",
                "source_documents": [],
                "question": question,
            }

    def clear_memory(self):
        """Clear conversation history."""
        self.memory.clear()
        logger.info("Conversation memory cleared")

    @staticmethod
    def format_source_references(source_docs: List[Document]) -> str:
        """Format source documents into readable references."""
        if not source_docs:
            return "  (no source references)"

        refs = []
        seen = set()
        for doc in source_docs:
            meta = doc.metadata
            filename = meta.get("source_filename") or meta.get("source", "Unknown")
            page = meta.get("page", "?")
            key = f"{filename}-{page}"
            if key not in seen:
                seen.add(key)
                page_num = page + 1 if isinstance(page, int) else page
                refs.append(f"  • {filename}  —  page {page_num}")

        return "\n".join(refs)
