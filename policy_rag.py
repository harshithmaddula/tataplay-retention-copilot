
"""Policy retrieval, grounded answering and RAG evaluation."""

import os
import re

from pathlib import Path
from collections import Counter
from functools import lru_cache

import pandas as pd
import chromadb

from chromadb.utils import embedding_functions

import mock_llm

from llm_client import (
    call_llm,
    reset_run,
    get_stats
)


ROOT = Path(__file__).resolve().parent

POLICY_DIR = ROOT / "data" / "policies"
RAW_DIR = ROOT / "data" / "raw"
OUTPUT_DIR = ROOT / "outputs"

FALLBACK = (
    "I don't have enough information to answer that."
)

GROUNDED_PROMPT = (
    "POLICY ASSISTANT. "
    "Answer the question using only the context below. "
    "Do not invent policy information. "
    "If the context does not contain the answer, "
    f"respond exactly: {FALLBACK}"
)

UNGROUNDED_PROMPT = (
    "POLICY ASSISTANT. Answer the question."
)


def print_section(title):
    """Print a formatted section heading."""

    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def chunk_text(text, size=400, overlap=60):
    """Split text into overlapping character-based chunks."""

    if size <= 0 or not 0 <= overlap < size:

        raise ValueError(
            "Require size > 0 and 0 <= overlap < size."
        )

    step = size - overlap

    return [
        text[start:start + size]
        for start in range(0, len(text), step)
        if start + overlap < len(text)
    ]


def load_policies():
    """Load the five supplied policy documents."""

    policies = {
        path.name: path.read_text(encoding="utf-8")
        for path in sorted(POLICY_DIR.glob("*.txt"))
    }

    assert len(policies) == 5

    return policies


@lru_cache(maxsize=1)
def get_embedding_function():
    """Load the configured MiniLM embedding backend."""

    backend = os.getenv(
        "EMBEDDING_BACKEND",
        "sentence_transformer"
    ).lower()

    if backend == "onnx":

        print("Embedding backend: ONNXMiniLM_L6_V2")

        return embedding_functions.ONNXMiniLM_L6_V2()

    if backend == "sentence_transformer":

        print("Embedding backend: SentenceTransformer")
        print("Model: all-MiniLM-L6-v2")

        return (
            embedding_functions
            .SentenceTransformerEmbeddingFunction(
                model_name="all-MiniLM-L6-v2"
            )
        )

    raise ValueError(
        f"Unsupported embedding backend: {backend}"
    )


class PolicyRAG:
    """In-memory policy retrieval and grounded answering."""

    def __init__(
        self,
        size=400,
        overlap=60,
        threshold=0.32
    ):
        """Create a policy collection using the specified chunks."""

        self.size = size
        self.overlap = overlap
        self.threshold = threshold

        self.policies = load_policies()

        self.embedding_function = (
            get_embedding_function()
        )

        self.client = chromadb.Client()

        collection_name = (
            f"tataplay_policies_{size}_{overlap}"
        )

        # Rebuild the collection when repeating an experiment.
        existing_names = {
            collection.name
            if hasattr(collection, "name")
            else str(collection)
            for collection in self.client.list_collections()
        }

        if collection_name in existing_names:

            self.client.delete_collection(
                name=collection_name
            )

        self.collection = self.client.create_collection(
            name=collection_name,
            embedding_function=self.embedding_function,
            configuration={
                "hnsw": {
                    "space": "cosine"
                }
            }
        )

        self.chunk_counts = {}

        self.build_index()

    def build_index(self):
        """Chunk and index all policy documents."""

        ids = []
        documents = []
        metadatas = []

        for source, text in self.policies.items():

            chunks = chunk_text(
                text,
                size=self.size,
                overlap=self.overlap
            )

            self.chunk_counts[source] = len(chunks)

            for index, chunk in enumerate(chunks):

                ids.append(
                    f"{source}::{index}"
                )

                documents.append(chunk)

                metadatas.append({
                    "source": source,
                    "chunk": index
                })

        assert len(ids) == len(set(ids))

        self.collection.add(
            ids=ids,
            documents=documents,
            metadatas=metadatas
        )

        assert self.collection.count() == len(ids)

    def retrieve(self, query, k=3):
        """Return the top-k chunks with cosine similarities."""

        if not query.strip():

            raise ValueError(
                "Query must not be empty."
            )

        if k < 1:

            raise ValueError(
                "k must be at least 1."
            )

        result = self.collection.query(
            query_texts=[query],
            n_results=min(
                k,
                self.collection.count()
            ),
            include=[
                "documents",
                "metadatas",
                "distances"
            ]
        )

        retrieved = []

        for text, metadata, distance in zip(
            result["documents"][0],
            result["metadatas"][0],
            result["distances"][0]
        ):

            retrieved.append({
                "source": metadata["source"],
                "chunk": metadata["chunk"],
                "similarity": float(1.0 - distance),
                "text": text
            })

        return retrieved

    def answer(self, question, retrieved=None):
        """Answer using retrieved policy context or abstain."""

        if retrieved is None:

            retrieved = self.retrieve(
                question,
                k=3
            )

        if (
            not retrieved
            or retrieved[0]["similarity"] < self.threshold
        ):

            return FALLBACK, []

        context = format_context(retrieved)

        user_message = (
            "CONTEXT:\n"
            + context
            + "\nQUESTION:\n"
            + question
        )

        messages = [
            {
                "role": "system",
                "content": GROUNDED_PROMPT
            },
            {
                "role": "user",
                "content": user_message
            }
        ]

        response = call_llm(
            messages,
            temperature=0.0,
            max_tokens=300
        )

        sources = list(dict.fromkeys(
            chunk["source"]
            for chunk in retrieved
        ))

        return response, sources


def format_context(retrieved):
    """Format retrieved chunks with their source filenames."""

    return "\n\n".join(
        f"[{chunk['source']}]\n{chunk['text']}"
        for chunk in retrieved
    )


@lru_cache(maxsize=1)
def get_default_rag():
    """Create the reusable primary policy assistant."""

    return PolicyRAG(
        size=400,
        overlap=60,
        threshold=0.32
    )


def retrieve(query, k=3):
    """Retrieve policy chunks from the primary collection."""

    return get_default_rag().retrieve(
        query,
        k=k
    )


def answer(question):
    """Answer a policy question using the primary collection."""

    return get_default_rag().answer(question)


def keyword_tokens(text):
    """Extract lowercase words excluding supplied stopwords."""

    return (
        set(re.findall(r"[a-z]+", text.lower()))
        - mock_llm.STOP
    )


def keyword_retrieve(question, policies):
    """Select the policy with the largest keyword overlap."""

    query_words = keyword_tokens(question)

    scores = {
        source: len(
            query_words & keyword_tokens(text)
        )
        for source, text in policies.items()
    }

    # Highest score first; alphabetical filename breaks ties.
    return sorted(
        scores,
        key=lambda source: (
            -scores[source],
            source
        )
    )[0]


def contains_fact(text, fact):
    """Check a fact while ignoring case and whitespace changes."""

    if not fact:

        return False

    normalized_text = " ".join(
        text.lower().split()
    )

    normalized_fact = " ".join(
        fact.lower().split()
    )

    return normalized_fact in normalized_text


def evaluate_retrieval(rag, questions):
    """Measure semantic retrieval and keyword baseline results."""

    records = []

    for row in questions.itertuples(index=False):

        chunks = rag.retrieve(
            row.question,
            k=3
        )

        sources = [
            chunk["source"]
            for chunk in chunks
        ]

        answerable = bool(row.expected_file)

        keyword_source = keyword_retrieve(
            row.question,
            rag.policies
        )

        fact_at_3 = (
            answerable
            and any(
                contains_fact(
                    chunk["text"],
                    row.expected_fact
                )
                for chunk in chunks
            )
        )

        records.append({
            "question": row.question,
            "expected_file": row.expected_file,
            "expected_fact": row.expected_fact,
            "answerable": answerable,
            "top1_source": sources[0],
            "top1_similarity": chunks[0]["similarity"],
            "hit_at_1": (
                answerable
                and sources[0] == row.expected_file
            ),
            "hit_at_3": (
                answerable
                and row.expected_file in sources
            ),
            "fact_at_3": fact_at_3,
            "keyword_source": keyword_source,
            "keyword_hit": (
                answerable
                and keyword_source == row.expected_file
            ),
            "retrieved": chunks
        })

    return pd.DataFrame(records)


def report_chunk_counts(rag):
    """Display per-policy chunk counts."""

    print_section(
        f"CHUNKING: SIZE={rag.size}, OVERLAP={rag.overlap}"
    )

    for source, count in rag.chunk_counts.items():

        print(f"{source}: {count}")

    total = rag.collection.count()

    print(f"Total chunks: {total}")

    return total


def report_retrieval(results):
    """Report file hits, similarities and keyword performance."""

    print_section("SEMANTIC RETRIEVAL EVALUATION")

    answerable = results.loc[
        results["answerable"]
    ]

    unanswerable = results.loc[
        ~results["answerable"]
    ]

    columns = [
        "question",
        "top1_source",
        "top1_similarity",
        "hit_at_1",
        "hit_at_3",
        "keyword_hit"
    ]

    print(
        results[columns]
        .round(4)
        .to_string(index=False)
    )

    top1_hits = int(answerable["hit_at_1"].sum())
    top3_hits = int(answerable["hit_at_3"].sum())
    keyword_hits = int(answerable["keyword_hit"].sum())

    print(f"\nAnswerable questions: {len(answerable)}")
    print(f"Unanswerable questions: {len(unanswerable)}")

    print(f"Semantic top-1 hits: {top1_hits}/12")
    print(f"Semantic top-3 hits: {top3_hits}/12")
    print(f"Keyword top-1 hits: {keyword_hits}/12")

    print(
        f"Semantic top-1 accuracy: "
        f"{top1_hits / len(answerable):.2%}"
    )

    print(
        f"Keyword top-1 accuracy: "
        f"{keyword_hits / len(answerable):.2%}"
    )

    print("\nAnswerable similarity statistics:")

    print(
        answerable["top1_similarity"]
        .agg(["min", "max", "mean"])
        .round(6)
        .to_string()
    )

    print("\nUnanswerable similarities:")

    print(
        unanswerable[
            [
                "question",
                "top1_source",
                "top1_similarity"
            ]
        ].round(6).to_string(index=False)
    )

    print("\nKeyword baseline errors:")

    print(
        answerable.loc[
            ~answerable["keyword_hit"],
            [
                "question",
                "expected_file",
                "keyword_source"
            ]
        ].to_string(index=False)
    )

    closest = unanswerable.loc[
        unanswerable["top1_similarity"].idxmax()
    ]

    print("\nClosest unanswerable question:")
    print(closest["question"])
    print("Retrieved policy:", closest["top1_source"])
    print(
        "Similarity:",
        round(closest["top1_similarity"], 6)
    )


def calibrate_threshold(results):
    """Calculate the midpoint of the two similarity boundaries."""

    print_section("SIMILARITY THRESHOLD CALIBRATION")

    answerable_min = float(
        results.loc[
            results["answerable"],
            "top1_similarity"
        ].min()
    )

    unanswerable_max = float(
        results.loc[
            ~results["answerable"],
            "top1_similarity"
        ].max()
    )

    threshold = (
        answerable_min + unanswerable_max
    ) / 2.0

    margin = answerable_min - unanswerable_max

    print(
        f"Lowest answerable similarity: "
        f"{answerable_min:.6f}"
    )

    print(
        f"Highest unanswerable similarity: "
        f"{unanswerable_max:.6f}"
    )

    print(f"Selected threshold: {threshold:.6f}")
    print(f"Separation margin: {margin:.6f}")

    if margin <= 0:

        print(
            "[WARNING] Similarity ranges overlap. "
            "A single threshold cannot perfectly "
            "separate these questions."
        )

    else:

        print(
            "[PASS] Similarity ranges are separated."
        )

        print(
            f"Distance from threshold to each boundary: "
            f"{margin / 2:.6f}"
        )

    return threshold


def ungrounded_answer(question):
    """Generate an answer without retrieval or rejection."""

    return call_llm(
        [
            {
                "role": "system",
                "content": UNGROUNDED_PROMPT
            },
            {
                "role": "user",
                "content": question
            }
        ],
        temperature=0.0,
        max_tokens=300
    )


def evaluate_answers(
    rag,
    retrieval_results,
    compare_ungrounded=True
):
    """Evaluate grounded answers against the supplied facts."""

    records = []

    reset_run()

    for row in retrieval_results.itertuples(index=False):

        grounded, sources = rag.answer(
            row.question,
            retrieved=row.retrieved
        )

        fact_correct = (
            row.answerable
            and contains_fact(
                grounded,
                row.expected_fact
            )
        )

        records.append({
            "question": row.question,
            "expected_file": row.expected_file,
            "expected_fact": row.expected_fact,
            "answerable": row.answerable,
            "top1_source": row.top1_source,
            "top1_similarity": row.top1_similarity,
            "hit_at_3": row.hit_at_3,
            "fact_at_3": row.fact_at_3,
            "grounded_answer": grounded,
            "grounded_fact_correct": fact_correct,
            "fallback": grounded == FALLBACK,
            "sources": sources
        })

    results = pd.DataFrame(records)

    print("\nGrounded run API statistics:")
    print(get_stats())

    if compare_ungrounded:

        reset_run()

        results["ungrounded_answer"] = [
            ungrounded_answer(question)
            for question in results["question"]
        ]

        print("\nUngrounded run API statistics:")
        print(get_stats())

    return results


def report_answers(results):
    """Report grounded answer correctness and rejection results."""

    print_section("GROUNDED ANSWER EVALUATION")

    answerable = results.loc[
        results["answerable"]
    ]

    unanswerable = results.loc[
        ~results["answerable"]
    ]

    correct_facts = int(
        answerable["grounded_fact_correct"].sum()
    )

    fallback_count = int(
        unanswerable["fallback"].sum()
    )

    for row in results.itertuples(index=False):

        print("\n" + "-" * 70)
        print("Question:", row.question)
        print("Expected fact:", row.expected_fact or "None")
        print("Similarity:", round(row.top1_similarity, 6))
        print("Grounded answer:", row.grounded_answer)
        print("Sources:", row.sources)

        if row.answerable:

            print(
                "Expected fact present:",
                row.grounded_fact_correct
            )

        else:

            print("Correct fallback:", row.fallback)

    print(
        f"\nCorrect grounded facts: "
        f"{correct_facts}/{len(answerable)}"
    )

    print(
        f"Correct unanswerable fallbacks: "
        f"{fallback_count}/{len(unanswerable)}"
    )

    if "ungrounded_answer" in results.columns:

        print_section("UNGROUNDED ANSWER COMPARISON")

        unique_answers = (
            results["ungrounded_answer"]
            .unique()
        )

        print(
            f"Unique ungrounded answers: "
            f"{len(unique_answers)}"
        )

        for response in unique_answers:

            print("Ungrounded response:", response)

    return correct_facts, fallback_count


def save_rag_evaluation(results):
    """Save the required RAG evaluation CSV."""

    print_section("RAG OUTPUT")

    columns = [
        "question",
        "expected_file",
        "top1_source",
        "top1_similarity",
        "hit_at_3",
        "grounded_answer",
        "ungrounded_answer"
    ]

    output = results[columns].copy()

    assert len(output) == 16

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    path = OUTPUT_DIR / "rag_eval.csv"

    output.to_csv(
        path,
        index=False
    )

    reloaded = pd.read_csv(
        path,
        keep_default_na=False
    )

    assert len(reloaded) == 16
    assert reloaded.columns.tolist() == columns

    print(f"Saved: {path}")
    print(f"Rows: {len(reloaded)}")
    print("[PASS] RAG output schema verified.")


def compare_chunk_sizes(
    primary_rag,
    primary_results,
    questions
):
    """Evaluate the alternative 200-character chunk configuration."""

    print_section("CHUNK SIZE COMPARISON")

    small_rag = PolicyRAG(
        size=200,
        overlap=30,

        # Keep the primary threshold fixed to isolate
        # the effect of changing chunk configuration.
        threshold=primary_rag.threshold
    )

    small_count = report_chunk_counts(small_rag)

    answerable_questions = questions.loc[
        questions["expected_file"] != ""
    ].copy()

    small_retrieval = evaluate_retrieval(
        small_rag,
        answerable_questions
    )

    small_results = evaluate_answers(
        small_rag,
        small_retrieval,
        compare_ungrounded=False
    )

    primary_answerable = primary_results.loc[
        primary_results["answerable"]
    ]

    comparison = pd.DataFrame([
        {
            "chunk_size": 400,
            "overlap": 60,
            "chunks": primary_rag.collection.count(),
            "fact_at_3": int(
                primary_answerable["fact_at_3"].sum()
            ),
            "correct_grounded_answers": int(
                primary_answerable[
                    "grounded_fact_correct"
                ].sum()
            )
        },
        {
            "chunk_size": 200,
            "overlap": 30,
            "chunks": small_count,
            "fact_at_3": int(
                small_results["fact_at_3"].sum()
            ),
            "correct_grounded_answers": int(
                small_results[
                    "grounded_fact_correct"
                ].sum()
            )
        }
    ])

    print("\nChunk configuration comparison:")

    print(
        comparison.to_string(index=False)
    )

    print("\nSmall-chunk answer failures:")

    print(
        small_results.loc[
            ~small_results["grounded_fact_correct"],
            [
                "question",
                "expected_fact",
                "top1_similarity",
                "fact_at_3",
                "grounded_answer"
            ]
        ].to_string(index=False)
    )

    return comparison


def validate_references(
    rag,
    retrieval_results,
    answer_results,
    comparison
):
    """Compare measured results with assignment references."""

    print_section("REFERENCE CHECKPOINT VALIDATION")

    answerable = retrieval_results.loc[
        retrieval_results["answerable"]
    ]

    unanswerable = retrieval_results.loc[
        ~retrieval_results["answerable"]
    ]

    checks = {
        "Primary chunk count": (
            rag.collection.count(), 13
        ),
        "Top-1 file hits": (
            int(answerable["hit_at_1"].sum()), 12
        ),
        "Top-3 file hits": (
            int(answerable["hit_at_3"].sum()), 12
        ),
        "Primary top-3 fact hits": (
            int(answerable["fact_at_3"].sum()), 12
        ),
        "Grounded correct facts": (
            int(
                answer_results[
                    "grounded_fact_correct"
                ].sum()
            ), 12
        ),
        "Unanswerable fallbacks": (
            int(
                answer_results.loc[
                    ~answer_results["answerable"],
                    "fallback"
                ].sum()
            ), 4
        ),
        "Unique ungrounded answers": (
            answer_results[
                "ungrounded_answer"
            ].nunique(), 1
        ),
        "Small chunk count": (
            int(comparison.iloc[1]["chunks"]), 25
        ),
        "Small chunk top-3 fact hits": (
            int(comparison.iloc[1]["fact_at_3"]), 11
        ),
        "Small chunk grounded answers": (
            int(
                comparison.iloc[1][
                    "correct_grounded_answers"
                ]
            ), 8
        )
    }

    all_passed = True

    for name, (actual, expected) in checks.items():

        passed = actual == expected

        all_passed = all_passed and passed

        status = "PASS" if passed else "CHECK"

        print(
            f"[{status}] {name}: "
            f"actual={actual}, expected={expected}"
        )

    keyword_hits = int(
        answerable["keyword_hit"].sum()
    )

    keyword_passed = abs(keyword_hits - 9) <= 1

    all_passed = all_passed and keyword_passed

    print(
        f"[{'PASS' if keyword_passed else 'CHECK'}] "
        f"Keyword hits: {keyword_hits}/12"
    )

    similarity_checks = [
        (
            "Answerable minimum",
            answerable["top1_similarity"].min(),
            0.334
        ),
        (
            "Answerable maximum",
            answerable["top1_similarity"].max(),
            0.637
        ),
        (
            "Answerable mean",
            answerable["top1_similarity"].mean(),
            0.51
        )
    ]

    for index, (actual, expected) in enumerate(
        zip(
            unanswerable["top1_similarity"],
            [0.069, -0.047, 0.295, 0.304]
        ),
        start=1
    ):

        similarity_checks.append((
            f"Unanswerable similarity {index}",
            actual,
            expected
        ))

    for name, actual, expected in similarity_checks:

        passed = abs(actual - expected) <= 0.05

        all_passed = all_passed and passed

        print(
            f"[{'PASS' if passed else 'CHECK'}] "
            f"{name}: {actual:.6f}"
        )

    return all_passed


def main():
    """Execute the complete policy RAG evaluation."""

    os.environ["LLM_MODE"] = "mock"

    questions = pd.read_csv(
        RAW_DIR / "policy_eval.csv",
        keep_default_na=False
    )

    assert len(questions) == 16
    assert questions["expected_file"].ne("").sum() == 12
    assert questions["expected_file"].eq("").sum() == 4

    print_section("POLICY RAG INITIALIZATION")

    rag = get_default_rag()

    chunk_count = report_chunk_counts(rag)

    assert chunk_count == 13

    retrieval_results = evaluate_retrieval(
        rag,
        questions
    )

    report_retrieval(retrieval_results)

    rag.threshold = calibrate_threshold(
        retrieval_results
    )

    answer_results = evaluate_answers(
        rag,
        retrieval_results
    )

    report_answers(answer_results)

    save_rag_evaluation(answer_results)

    comparison = compare_chunk_sizes(
        rag,
        answer_results,
        questions
    )

    all_passed = validate_references(
        rag,
        retrieval_results,
        answer_results,
        comparison
    )

    if all_passed:

        print_section("SUCCESS: PART D4 COMPLETED")

    else:

        print_section(
            "PART D4 EXECUTED: REVIEW CHECKPOINT DIFFERENCES"
        )

    print("Policy chunking: Completed")
    print("MiniLM embeddings: Completed")
    print("ChromaDB retrieval: Completed")
    print("Keyword baseline: Completed")
    print("Threshold calibration: Completed")
    print("Grounded answer evaluation: Completed")
    print("Chunk-size comparison: Completed")
    print("Reference checkpoints passed:", all_passed)

    print(
        "\nRequired artifact: outputs/rag_eval.csv"
    )


if __name__ == "__main__":
    main()
