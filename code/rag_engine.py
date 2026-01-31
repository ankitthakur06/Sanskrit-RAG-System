import os
import re
from langchain_community.llms import LlamaCpp
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.prompts import PromptTemplate

class SanskritRAGEngine:
    def __init__(self):
        base_dir = os.path.dirname(__file__)
        
        # Use Mistral model (no fallback)
        self.model_path = os.path.abspath(
            os.path.join(base_dir, "..", "models", ".cache", "huggingface", "mistral-7b-instruct-v0.1.Q4_K_S.gguf")
        )
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"Mistral model not found at {self.model_path}. Download it into models/.cache/huggingface/")
        self.model_name = "Mistral-7B"

        self.db_dir = os.path.abspath(os.path.join(base_dir, "..", "db_v2"))

        # 1️⃣ Initialize Embeddings
        self.embeddings = HuggingFaceEmbeddings(
            model_name="intfloat/multilingual-e5-base",
            model_kwargs={'device': 'cpu'}
        )

        # 2️⃣ Load Vector Store
        print("Loading Vector Store...")
        self.vectorstore = Chroma(
            persist_directory=self.db_dir,
            embedding_function=self.embeddings
        )

        # 3️⃣ Initialize LLM - Auto-configured based on model
        print(f"Loading {self.model_name}...")
        
        # LLM configuration for Mistral optimized for CPU
        llm_kwargs = dict(
            temperature=0.0,
            max_tokens=64,
            n_ctx=1024,
            top_p=0.9,
        )
        import multiprocessing
        cpu_count = multiprocessing.cpu_count()
        self.llm = LlamaCpp(
            model_path=self.model_path,
            verbose=False,
            n_threads=min(cpu_count, 12),
            n_batch=256,
            stop=["\n\n", "Question:"],
            **llm_kwargs
        )

        # 4️⃣ Prompt Template - Force a short Sanskrit extraction answer (phrase-level)
        # Instruct model to prefer returning the exact source sentence when present
        self.template = """[INST] You are a Sanskrit scholar. Your task is to extract the answer from the context ONLY.

    Context:
    {context}

    Question: {question}

    IMPORTANT: If the answer appears verbatim in the context, return that exact source sentence (no explanation, no translation, do not repeat the question). Otherwise return a concise Sanskrit phrase (3-6 words). Answer must be only Sanskrit text.

    Answer:[/INST]"""

        self.prompt = PromptTemplate(
            template=self.template,
            input_variables=["context", "question"]
        )

    def query(self, user_input):
        # 5️⃣ Retrieve relevant docs
        # Retrieve a single most-relevant chunk to keep context short
        docs = self.vectorstore.max_marginal_relevance_search(
            user_input, k=1, fetch_k=10
        )
        # Truncate long chunks to avoid exceeding context window; keep ~1200 chars
        max_chars = 1200
        context_parts = []
        for i, doc in enumerate(docs, 1):
            content = doc.page_content
            if len(content) > max_chars:
                content = content[:max_chars].rsplit('\n', 1)[0]
            context_parts.append(f"[Source {i}]\n{content}")
        context = "\n\n".join(context_parts)

        # 6️⃣ Generate answer strictly from context
        formatted_prompt = self.prompt.format(context=context, question=user_input)
        response = self.llm.invoke(formatted_prompt)

        # 7️⃣ Clean output - remove artifacts
        clean_response = response.strip()

        if "Question:" in clean_response:
            clean_response = clean_response.split("Question:")[0].strip()

        # Remove trailing common markers
        for phrase in ["||"]:
            if phrase in clean_response:
                clean_response = clean_response.split(phrase)[0].strip()

        # Extract Devanagari tokens from model response
        words = re.findall(r"[\u0900-\u097F]+", clean_response)
        short_answer = " ".join(words[:6]) if words else clean_response

        # Detect poor responses (echoed question or too short) and fallback to source extraction
        # Build set of meaningful keywords from user_input (exclude common interrogatives)
        interrogatives = {"किम", "कः", "का", "कति", "कदा", "कथम्", "कुतः", "कुत्र", "किन्तु", "अत्र"}
        query_tokens = re.findall(r"[\u0900-\u097F]+", user_input)
        keywords = [t for t in query_tokens if t not in interrogatives]

        def looks_like_echo(ans, q_tokens):
            if not ans:
                return True
            ans_tokens = re.findall(r"[\u0900-\u097F]+", ans)
            if len(ans_tokens) <= 2:
                # very short answers may be insufficient
                return True
            # if most tokens in answer are from the question tokens, it's likely an echo
            overlap = sum(1 for t in ans_tokens if t in q_tokens)
            return overlap >= len(ans_tokens) - 1

        if looks_like_echo(short_answer, query_tokens):
            # Search retrieved docs for a sentence containing keywords
            def extract_sentence_from_docs(keywords, docs):
                if not keywords:
                    return None
                kw_set = set(keywords)
                for doc in docs:
                    content = doc.page_content
                    # split into candidate sentences by danda or newline or commas
                    candidates = re.split(r"[।\n]+", content)
                    for sent in candidates:
                        if not sent or len(sent.strip()) < 4:
                            continue
                        # check if sentence contains at least one keyword
                        sent_tokens = re.findall(r"[\u0900-\u097F]+", sent)
                        if any(k in sent for k in keywords):
                            # clean whitespace and quote marks
                            s = sent.strip()
                            s = s.strip('""""')
                            # If sentence lacks ending danda, add one for clarity
                            if not s.endswith('।'):
                                s = s.rstrip() + '।'
                            return s
                return None

            fallback = extract_sentence_from_docs(keywords, docs)
            if fallback:
                return fallback, docs
            # No relevant sentence found in sources -> return clear Sanskrit no-answer
            return "स्रोतेषु उत्तरं न लभ्यते।", docs

        return short_answer, docs


if __name__ == "__main__":
    db_path = os.path.join(os.path.dirname(__file__), "..", "db_v2")
    if os.path.exists(db_path):
        engine = SanskritRAGEngine()
        print(f"✅ Model: {engine.model_name}")
        print("-" * 60)
        query_text = "गोवर्धनदासस्य पुत्रः किम् आनीतवान्?"
        ans, docs = engine.query(query_text)
        print(f"Query: {query_text}")
        print(f"Answer: {ans}")
        print("-" * 60)
        print(f"📚 Retrieved {len(docs)} source(s)")
    else:
        print("DB not found. Run ingest.py first.")
