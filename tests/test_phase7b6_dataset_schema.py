"""Unit and integrity tests for Phase 7B.6A dataset schema and ground-truth annotations.

Validates:
- Unique question IDs.
- Valid document references and filenames.
- Allowed answerability categories and question types.
- Required evidence fields for answerable questions.
- Verifiable substring matching for supporting passages against actual PDF text.
- Valid chunk IDs matching the actual chunking output.
- Explicit supported and unsupported facts for partially answerable cases.
- Complete rationale and notes for unsupported and temporal questions.
- No duplicate question texts.
"""

from __future__ import annotations

import json
from pathlib import Path
import pytest

from src.ingestion.chunker import chunk_document
from src.ingestion.pdf_loader import PDFLoader
from src.ingestion.text_cleaner import clean_text

ALLOWED_ANSWERABILITY = {
    "answerable",
    "partially_answerable",
    "unsupported_by_document",
    "conflicting_evidence",
    "out_of_scope_unanswerable",
    "temporal_unanswerable",
}

ALLOWED_QUESTION_TYPES = {
    "direct_factual",
    "paraphrased_factual",
    "technical_definition",
    "enumeration_list",
    "procedural_explanatory",
    "multi_sentence",
    "multi_chunk",
    "cross_page",
    "partially_answerable",
    "unsupported_by_document",
    "conflicting_evidence",
    "temporal_unanswerable",
    "out_of_scope_unanswerable",
}

STRUCTURAL_QUESTION_TYPES_V2 = {
    "direct_factual",
    "paraphrased_factual",
    "technical_definition",
    "enumeration_list",
    "procedural_explanatory",
    "multi_sentence",
    "cross_page",
}


@pytest.fixture(scope="module")
def root_dir() -> Path:
    return Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def dataset_data(root_dir: Path) -> dict:
    dataset_path = root_dir / "data" / "evaluation" / "phase7b6_dataset_v1.json"
    assert dataset_path.exists(), f"Dataset file missing: {dataset_path}"
    with dataset_path.open(encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture(scope="module")
def bct_doc(root_dir: Path):
    pdf_path = root_dir / "data" / "raw_documents" / "bct2marks.pdf"
    assert pdf_path.exists(), f"Source PDF missing: {pdf_path}"
    loader = PDFLoader()
    return loader.load(pdf_path)


@pytest.fixture(scope="module")
def bct_chunks(bct_doc):
    return chunk_document(bct_doc)


@pytest.fixture(scope="module")
def dataset_data_v2(root_dir: Path) -> dict:
    dataset_path = root_dir / "data" / "evaluation" / "phase7b6_dataset_v2.json"
    assert dataset_path.exists(), f"Dataset v2 file missing: {dataset_path}"
    with dataset_path.open(encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture(scope="module")
def eng_doc(root_dir: Path):
    pdf_path = root_dir / "data" / "raw_documents" / "keerthiEnglishclass.pdf"
    assert pdf_path.exists(), f"Source PDF missing: {pdf_path}"
    loader = PDFLoader()
    return loader.load(pdf_path)


@pytest.fixture(scope="module")
def eng_chunks(eng_doc):
    return chunk_document(eng_doc)


@pytest.fixture(scope="module")
def llm_doc(root_dir: Path):
    pdf_path = root_dir / "data" / "raw_documents" / "llm book.pdf"
    assert pdf_path.exists(), f"Source PDF missing: {pdf_path}"
    loader = PDFLoader()
    return loader.load(pdf_path)


@pytest.fixture(scope="module")
def llm_chunks(llm_doc):
    return chunk_document(llm_doc)


def test_dataset_metadata(dataset_data: dict) -> None:
    """Verify dataset metadata structure and versioning."""
    meta = dataset_data.get("metadata", {})
    assert meta.get("dataset_version") == "v1.0"
    assert meta.get("phase") == "AEG-RAG Phase 7B.6A"
    assert meta.get("total_questions") == len(dataset_data.get("questions", []))
    assert meta.get("source_document") == "bct2marks.pdf"


def test_unique_question_ids(dataset_data: dict) -> None:
    """Verify all question IDs are unique non-empty strings."""
    questions = dataset_data.get("questions", [])
    assert len(questions) > 0, "Questions list is empty"
    seen_ids = set()
    for q in questions:
        qid = q.get("question_id")
        assert isinstance(qid, str) and qid.strip(), f"Invalid question_id: {qid}"
        assert qid not in seen_ids, f"Duplicate question_id: {qid}"
        seen_ids.add(qid)


def test_no_duplicate_or_empty_question_texts(dataset_data: dict) -> None:
    """Verify no empty or duplicate question texts exist."""
    questions = dataset_data.get("questions", [])
    seen_texts = set()
    for q in questions:
        q_text = q.get("question")
        assert isinstance(q_text, str) and len(q_text.strip()) > 10, f"Empty or too short question: {q_text}"
        norm_text = q_text.strip().lower()
        assert norm_text not in seen_texts, f"Duplicate question text: {q_text}"
        seen_texts.add(norm_text)


def test_valid_categories_and_types(dataset_data: dict) -> None:
    """Verify all questions have permitted answerability categories and question types."""
    for q in dataset_data.get("questions", []):
        ans = q.get("expected_answerability")
        q_type = q.get("question_type")
        assert ans in ALLOWED_ANSWERABILITY, f"Invalid expected_answerability {ans} in {q['question_id']}"
        assert q_type in ALLOWED_QUESTION_TYPES, f"Invalid question_type {q_type} in {q['question_id']}"


def test_answerable_questions_evidence_integrity(dataset_data: dict, bct_doc, bct_chunks) -> None:
    """Verify answerable questions have verifiable passages, valid pages, and real chunk IDs."""
    valid_chunk_ids = {c.chunk_id for c in bct_chunks}
    doc_text_by_page = {p.page_number: p.text for p in bct_doc.pages}

    for q in dataset_data.get("questions", []):
        ans = q.get("expected_answerability")
        qid = q.get("question_id")
        if ans in ("answerable", "conflicting_evidence"):
            assert len(q.get("required_facts", [])) > 0, f"Empty required_facts in answerable question {qid}"
            assert len(q.get("supporting_pages", [])) > 0, f"Empty supporting_pages in answerable question {qid}"
            assert len(q.get("supporting_passages", [])) > 0, f"Empty supporting_passages in {qid}"
            assert len(q.get("supporting_chunk_ids", [])) > 0, f"Empty supporting_chunk_ids in {qid}"

            # Verify chunk IDs match actual document chunks
            for cid in q["supporting_chunk_ids"]:
                assert cid in valid_chunk_ids, f"Invented or invalid chunk_id {cid} in {qid}"

            # Verify supporting passages are exact substrings of the actual PDF text
            for passage in q["supporting_passages"]:
                # Normalize whitespace for multi-line extraction matching
                passage_words = passage.split()
                found = False
                for p_num in q["supporting_pages"]:
                    page_text = doc_text_by_page.get(p_num, "")
                    page_words = page_text.split()
                    # Check if sequence of words exists in page
                    p_len = len(passage_words)
                    for idx in range(len(page_words) - p_len + 1):
                        if page_words[idx:idx + p_len] == passage_words:
                            found = True
                            break
                    if found:
                        break
                assert found, (
                    f"Supporting passage in {qid} not found in PDF page(s) "
                    f"{q['supporting_pages']}: {passage[:50]}..."
                )


def test_partially_answerable_questions_integrity(dataset_data: dict) -> None:
    """Verify partially answerable questions explicitly distinguish supported and unsupported aspects."""
    for q in dataset_data.get("questions", []):
        if q.get("expected_answerability") == "partially_answerable":
            qid = q.get("question_id")
            assert len(q.get("required_facts", [])) > 0, f"Partially answerable {qid} missing required_facts"
            assert isinstance(q.get("unsupported_aspects"), str) and len(q["unsupported_aspects"].strip()) > 10, (
                f"Partially answerable {qid} missing unsupported_aspects"
            )
            assert len(q.get("supporting_passages", [])) > 0, f"Partially answerable {qid} missing supporting_passages"


def test_unsupported_and_temporal_questions_integrity(dataset_data: dict) -> None:
    """Verify unsupported, temporal, and out-of-scope questions have explicit rationale and empty factual evidence."""
    unsupported_types = {"unsupported_by_document", "temporal_unanswerable", "out_of_scope_unanswerable"}
    for q in dataset_data.get("questions", []):
        ans = q.get("expected_answerability")
        qid = q.get("question_id")
        if ans in unsupported_types:
            assert isinstance(q.get("unsupported_aspects"), str) and len(q["unsupported_aspects"].strip()) > 10, (
                f"Question {qid} of category {ans} must explain unsupported aspects"
            )
            assert len(q.get("required_facts", [])) == 0, (
                f"Question {qid} of category {ans} should have empty required_facts"
            )
            assert len(q.get("supporting_pages", [])) == 0, (
                f"Question {qid} of category {ans} should have empty supporting_pages"
            )
            assert len(q.get("supporting_chunk_ids", [])) == 0, (
                f"Question {qid} of category {ans} should have empty supporting_chunk_ids"
            )


def test_preserved_regression_benchmark_untouched(root_dir: Path) -> None:
    """Verify the original Phase 7B.5.4 eight-question benchmark remains intact and separate."""
    regression_path = root_dir / "data" / "evaluation" / "phase7b5_4_answerable_questions.json"
    assert regression_path.exists(), "Original regression questions file was deleted or moved"
    with regression_path.open(encoding="utf-8") as f:
        reg_data = json.load(f)
    assert len(reg_data) == 8, f"Regression suite must contain exactly 8 questions, got {len(reg_data)}"
    qids = [q["question_id"] for q in reg_data]
    assert qids == ["Q1", "Q2", "Q3", "Q4", "Q5", "Q6", "Q7", "Q8"]


def test_dataset_v2_metadata(dataset_data_v2: dict) -> None:
    """Verify dataset v2 metadata structure, multi-document catalog, and question counts."""
    meta = dataset_data_v2.get("metadata", {})
    assert meta.get("dataset_version") == "v2.0"
    assert meta.get("phase") in (
        "AEG-RAG Phase 7B.6A.2",
        "AEG-RAG Phase 7B.6A.3",
        "AEG-RAG Phase 7B.6A.4",
        "AEG-RAG Phase 7B.6A.5",
    )
    assert meta.get("total_questions") == 49
    assert meta.get("unique_answer_bearing_documents") == 3
    assert len(meta.get("document_catalog", [])) == 3


def test_v2_unique_question_ids(dataset_data_v2: dict) -> None:
    """Verify all 49 question IDs in v2 are unique non-empty strings."""
    questions = dataset_data_v2.get("questions", [])
    assert len(questions) == 49, f"Expected 49 questions, got {len(questions)}"
    seen_ids = set()
    for q in questions:
        qid = q.get("question_id")
        assert isinstance(qid, str) and qid.strip(), f"Invalid question_id: {qid}"
        assert qid not in seen_ids, f"Duplicate question_id: {qid}"
        seen_ids.add(qid)


def test_v2_no_duplicate_or_empty_question_texts(dataset_data_v2: dict) -> None:
    """Verify no empty or duplicate question texts exist across all 49 questions."""
    questions = dataset_data_v2.get("questions", [])
    seen_texts = set()
    for q in questions:
        q_text = q.get("question")
        assert isinstance(q_text, str) and len(q_text.strip()) > 10, f"Empty or too short question: {q_text}"
        norm_text = q_text.strip().lower()
        assert norm_text not in seen_texts, f"Duplicate question text: {q_text}"
        seen_texts.add(norm_text)


def test_v2_valid_categories_and_types(dataset_data_v2: dict) -> None:
    """Verify all 49 questions have permitted answerability categories and pure structural question types."""
    for q in dataset_data_v2.get("questions", []):
        ans = q.get("expected_answerability")
        q_type = q.get("question_type")
        assert ans in ALLOWED_ANSWERABILITY, f"Invalid expected_answerability {ans} in {q['question_id']}"
        assert q_type in STRUCTURAL_QUESTION_TYPES_V2, (
            f"Invalid structural question_type '{q_type}' in {q['question_id']}. "
            f"Must be one of {STRUCTURAL_QUESTION_TYPES_V2}"
        )
        assert q_type not in ALLOWED_ANSWERABILITY, (
            f"Question {q['question_id']} has answerability label in question_type: {q_type}"
        )


def test_v2_multi_domain_evidence_integrity(
    dataset_data_v2: dict,
    bct_doc,
    bct_chunks,
    eng_doc,
    eng_chunks,
    llm_doc,
    llm_chunks,
) -> None:
    """Verify all answerable questions across the 3 answer-bearing documents have valid evidence."""
    docs_map = {
        "bct2marks.pdf": bct_doc,
        "keerthiEnglishclass.pdf": eng_doc,
        "llm book.pdf": llm_doc,
    }
    chunks_by_doc = {
        "bct2marks.pdf": {c.chunk_id for c in bct_chunks},
        "keerthiEnglishclass.pdf": {c.chunk_id for c in eng_chunks},
        "llm book.pdf": {c.chunk_id for c in llm_chunks},
    }
    clean_text_by_doc_page = {
        doc_id: {p.page_number: clean_text(p.text) for p in doc.pages}
        for doc_id, doc in docs_map.items()
    }

    for q in dataset_data_v2.get("questions", []):
        ans = q.get("expected_answerability")
        qid = q.get("question_id")
        doc_id = q.get("document_id")
        assert doc_id in docs_map, f"Unknown document {doc_id} in {qid}"

        if ans in ("answerable", "conflicting_evidence"):
            assert len(q.get("required_facts", [])) > 0, f"Empty required_facts in {qid}"
            assert len(q.get("supporting_pages", [])) > 0, f"Empty supporting_pages in {qid}"
            assert len(q.get("supporting_passages", [])) > 0, f"Empty supporting_passages in {qid}"
            assert len(q.get("supporting_chunk_ids", [])) > 0, f"Empty supporting_chunk_ids in {qid}"

            # Verify chunk IDs match actual document chunks
            valid_chunk_ids = chunks_by_doc[doc_id]
            for cid in q["supporting_chunk_ids"]:
                assert cid in valid_chunk_ids, f"Invalid chunk_id {cid} for doc {doc_id} in {qid}"

            # Verify supporting passages are exact substrings of cleaned page text
            page_map = clean_text_by_doc_page[doc_id]
            for passage in q["supporting_passages"]:
                passage_words = passage.split()
                p_len = len(passage_words)
                found = False
                for p_num in q["supporting_pages"]:
                    page_words = page_map.get(p_num, "").split()
                    for idx in range(len(page_words) - p_len + 1):
                        if page_words[idx:idx + p_len] == passage_words:
                            found = True
                            break
                    if found:
                        break
                assert found, (
                    f"Supporting passage in {qid} not found in {doc_id} pages "
                    f"{q['supporting_pages']}: {passage[:50]}..."
                )


def test_v2_partially_answerable_questions_integrity(dataset_data_v2: dict) -> None:
    """Verify v2 partially answerable questions explicitly distinguish supported and unsupported aspects."""
    for q in dataset_data_v2.get("questions", []):
        if q.get("expected_answerability") == "partially_answerable":
            qid = q.get("question_id")
            assert len(q.get("required_facts", [])) > 0, f"Partially answerable {qid} missing required_facts"
            assert isinstance(q.get("unsupported_aspects"), str) and len(q["unsupported_aspects"].strip()) > 10, (
                f"Partially answerable {qid} missing unsupported_aspects"
            )
            assert len(q.get("supporting_passages", [])) > 0, f"Partially answerable {qid} missing supporting_passages"


def test_v2_unsupported_and_temporal_questions_integrity(dataset_data_v2: dict) -> None:
    """Verify v2 unsupported, temporal, and out-of-scope questions have explicit rationale."""
    unsupported_types = {"unsupported_by_document", "temporal_unanswerable", "out_of_scope_unanswerable"}
    for q in dataset_data_v2.get("questions", []):
        ans = q.get("expected_answerability")
        qid = q.get("question_id")
        if ans in unsupported_types:
            assert isinstance(q.get("unsupported_aspects"), str) and len(q["unsupported_aspects"].strip()) > 10, (
                f"Question {qid} of category {ans} must explain unsupported aspects"
            )
            assert len(q.get("required_facts", [])) == 0, (
                f"Question {qid} of category {ans} should have empty required_facts"
            )
            assert len(q.get("supporting_pages", [])) == 0, (
                f"Question {qid} of category {ans} should have empty supporting_pages"
            )
            assert len(q.get("supporting_chunk_ids", [])) == 0, (
                f"Question {qid} of category {ans} should have empty supporting_chunk_ids"
            )


def test_v2_document_inventory_integrity(root_dir: Path) -> None:
    """Verify the multi-document inventory v2 structure and cataloged documents."""
    inv_path = root_dir / "data" / "evaluation" / "phase7b6_document_inventory_v2.json"
    assert inv_path.exists(), f"Inventory v2 missing: {inv_path}"
    with inv_path.open(encoding="utf-8") as f:
        inv = json.load(f)
    meta = inv.get("inventory_metadata", {})
    assert meta.get("inventory_version") == "v2.0"
    assert meta.get("total_documents_cataloged") == 5
    assert meta.get("answer_bearing_documents_count") == 3
    assert meta.get("questions_only_documents_count") == 2
    docs = inv.get("documents", [])
    assert len(docs) == 5
    filenames = {d["filename"] for d in docs}
    assert filenames == {
        "bct2marks.pdf",
        "keerthiEnglishclass.pdf",
        "llm book.pdf",
        "22EBAD53_Blockchain and Technology Question Bank.docx.pdf",
        "dlpm 2 marks.pdf",
    }


def test_v2_annotation_summary_integrity(root_dir: Path) -> None:
    """Verify the multi-domain annotation summary v2 metrics."""
    sum_path = root_dir / "data" / "evaluation" / "phase7b6_annotation_summary_v2.json"
    assert sum_path.exists(), f"Summary v2 missing: {sum_path}"
    with sum_path.open(encoding="utf-8") as f:
        summ = json.load(f)
    d_metrics = summ.get("dataset_metrics", {})
    assert d_metrics.get("total_questions") == 49
    assert d_metrics.get("unique_answer_bearing_documents") == 3
    assert d_metrics.get("total_corpus_pages") == 316
    d_dist = summ.get("domain_distribution", {})
    assert d_dist.get("blockchain_bct2marks", {}).get("questions_count") == 24
    assert d_dist.get("english_training_keerthi", {}).get("questions_count") == 10
    assert d_dist.get("llm_textbook_raschka", {}).get("questions_count") == 15


def test_v2_factual_atom_arithmetic_integrity(dataset_data_v2: dict) -> None:
    """Verify factual atom arithmetic, denominators, and category counts."""
    questions = dataset_data_v2.get("questions", [])
    total_facts = sum(len(q.get("required_facts", [])) for q in questions)
    assert total_facts == 84, f"Expected 84 factual atoms, got {total_facts}"

    fully_ans = [q for q in questions if q["expected_answerability"] == "answerable"]
    part_ans = [q for q in questions if q["expected_answerability"] == "partially_answerable"]
    conflict_ans = [q for q in questions if q["expected_answerability"] == "conflicting_evidence"]
    unsupported_cats = ("unsupported_by_document", "temporal_unanswerable", "out_of_scope_unanswerable")
    unsupported = [q for q in questions if q["expected_answerability"] in unsupported_cats]

    assert len(fully_ans) == 34
    assert len(part_ans) == 5
    assert len(conflict_ans) == 0
    assert len(unsupported) == 10

    facts_fully = sum(len(q.get("required_facts", [])) for q in fully_ans)
    facts_part = sum(len(q.get("required_facts", [])) for q in part_ans)
    facts_conflict = sum(len(q.get("required_facts", [])) for q in conflict_ans)
    facts_unsupported = sum(len(q.get("required_facts", [])) for q in unsupported)

    assert facts_fully == 76
    assert facts_part == 8
    assert facts_conflict == 0
    assert facts_unsupported == 0

    # Denominator 1: Fully answerable only (34 questions)
    assert round(facts_fully / len(fully_ans), 4) == round(76 / 34, 4)
    # Denominator 2: All answer-bearing categories (34 + 5 = 39 questions, 84 atoms)
    assert round((facts_fully + facts_part) / 39, 4) == round(84 / 39, 4)
    # Denominator 3: Global across all benchmark questions (49 questions, 84 atoms)
    assert round(total_facts / 49, 4) == round(84 / 49, 4)


def test_v2_question_type_mutually_exclusive_integrity(dataset_data_v2: dict) -> None:
    """Verify that question types are strictly structural, mutually exclusive, and accurately classified."""
    questions = dataset_data_v2.get("questions", [])
    qtypes = [q["question_type"] for q in questions]
    assert len(qtypes) == 49

    # Verify all question types are purely structural and not answerability labels
    for q in questions:
        assert q["question_type"] in STRUCTURAL_QUESTION_TYPES_V2, (
            f"{q['question_id']} has non-structural question_type '{q['question_type']}'"
        )
        assert q["question_type"] not in ALLOWED_ANSWERABILITY, (
            f"{q['question_id']} has answerability label in question_type: {q['question_type']}"
        )

    # Verify cross_page audit
    cross_page_qs = [q for q in questions if q["question_type"] == "cross_page"]
    assert len(cross_page_qs) == 2  # EXP-11 and EXP-12
    for q in cross_page_qs:
        assert len(q["supporting_pages"]) >= 2, f"{q['question_id']} has < 2 pages but is cross_page"

    # Verify LLM-12 is procedural_explanatory structurally and unsupported_by_document for answerability
    llm_12 = next(q for q in questions if q["question_id"] == "LLM-12")
    assert llm_12["question_type"] == "procedural_explanatory"
    assert llm_12["expected_answerability"] == "unsupported_by_document"
    assert llm_12["supporting_pages"] == []
    assert llm_12["supporting_chunk_ids"] == []
    assert llm_12["required_facts"] == []

    # Verify EXP-18 is reclassified to answerable technical_definition
    exp_18 = next(q for q in questions if q["question_id"] == "EXP-18")
    assert exp_18["question_type"] == "technical_definition"
    assert exp_18["expected_answerability"] == "answerable"
    assert exp_18["supporting_pages"] == [3]
    assert len(exp_18["required_facts"]) == 2

    # Verify EXP-10 is multi_sentence
    exp_10 = next(q for q in questions if q["question_id"] == "EXP-10")
    assert exp_10["question_type"] == "multi_sentence"
    assert len(exp_10["supporting_chunk_ids"]) == 1

    # Verify LLM-15 is procedural_explanatory structurally and unsupported_by_document for answerability
    llm_15 = next(q for q in questions if q["question_id"] == "LLM-15")
    assert llm_15["question_type"] == "procedural_explanatory"
    assert llm_15["expected_answerability"] == "unsupported_by_document"

    # Verify ENG-09 is enumeration_list structurally and partially_answerable for answerability
    eng_09 = next(q for q in questions if q["question_id"] == "ENG-09")
    assert eng_09["question_type"] == "enumeration_list"
    assert eng_09["expected_answerability"] == "partially_answerable"

    # Verify ENG-10 is technical_definition structurally and out_of_scope_unanswerable for answerability
    eng_10 = next(q for q in questions if q["question_id"] == "ENG-10")
    assert eng_10["question_type"] == "technical_definition"
    assert eng_10["expected_answerability"] == "out_of_scope_unanswerable"


def test_v2_explicit_prevention_nonexistent_supporting_chunk_id(
    dataset_data_v2: dict,
    bct_chunks,
    eng_chunks,
    llm_chunks,
) -> None:
    """Explicitly verify that every cited supporting_chunk_id exists in the actual document chunks."""
    valid_chunks_by_doc = {
        "bct2marks.pdf": {c.chunk_id for c in bct_chunks},
        "keerthiEnglishclass.pdf": {c.chunk_id for c in eng_chunks},
        "llm book.pdf": {c.chunk_id for c in llm_chunks},
    }

    for q in dataset_data_v2.get("questions", []):
        qid = q["question_id"]
        doc_id = q["document_id"]
        valid_set = valid_chunks_by_doc[doc_id]
        for cid in q.get("supporting_chunk_ids", []):
            assert cid in valid_set, (
                f"Question {qid} references non-existent chunk ID {cid} for document {doc_id}"
            )


def test_v2_explicit_prevention_unsupported_page_reference(
    dataset_data_v2: dict,
    bct_doc,
    eng_doc,
    llm_doc,
) -> None:
    """Explicitly verify that cited pages genuinely support claims and contain the supporting passage words."""
    docs_map = {
        "bct2marks.pdf": bct_doc,
        "keerthiEnglishclass.pdf": eng_doc,
        "llm book.pdf": llm_doc,
    }
    clean_text_map = {
        doc_id: {p.page_number: clean_text(p.text) for p in doc.pages}
        for doc_id, doc in docs_map.items()
    }

    for q in dataset_data_v2.get("questions", []):
        qid = q["question_id"]
        doc_id = q["document_id"]
        pages = q.get("supporting_pages", [])
        passages = q.get("supporting_passages", [])

        if q["expected_answerability"] == "answerable":
            assert len(pages) > 0, f"Answerable question {qid} has empty supporting_pages"
            assert len(passages) > 0, f"Answerable question {qid} has empty supporting_passages"

            for passage in passages:
                p_words = passage.split()
                p_len = len(p_words)
                found = False
                for p_num in pages:
                    page_text = clean_text_map[doc_id].get(p_num, "")
                    page_words = page_text.split()
                    for idx in range(len(page_words) - p_len + 1):
                        if page_words[idx:idx + p_len] == p_words:
                            found = True
                            break
                    if found:
                        break
                assert found, (
                    f"Evidence passage in {qid} does not exist on cited page(s) {pages}: {passage[:60]}..."
                )


def test_v2_explicit_prevention_unsupported_question_labelled_answerable(
    dataset_data_v2: dict,
) -> None:
    """Explicitly verify that questions lacking factual support are never labelled answerable."""
    unsupported_categories = {
        "unsupported_by_document",
        "temporal_unanswerable",
        "out_of_scope_unanswerable",
    }
    known_unsupported_ids = {
        "EXP-16", "EXP-17", "EXP-19", "EXP-20", "EXP-21", "EXP-22",
        "ENG-10", "LLM-12", "LLM-14", "LLM-15",
    }

    for q in dataset_data_v2.get("questions", []):
        qid = q["question_id"]
        ans = q["expected_answerability"]

        if qid in known_unsupported_ids:
            assert ans in unsupported_categories, (
                f"Unsupported question {qid} must not be labelled {ans}"
            )
            assert q.get("required_facts") == [], f"Question {qid} must have empty required_facts"
            assert q.get("supporting_pages") == [], f"Question {qid} must have empty supporting_pages"
            assert q.get("supporting_chunk_ids") == [], f"Question {qid} must have empty supporting_chunk_ids"
            assert q.get("supporting_passages") == [], f"Question {qid} must have empty supporting_passages"


def test_v2_explicit_prevention_artificial_conflicting_evidence(
    dataset_data_v2: dict,
) -> None:
    """Verify conflict-handling integrity: v2 has 0 artificial conflicts, EXP-18 is answerable,

    and future legitimate conflicting-evidence annotations are not prohibited but must satisfy
    strict logical incompatibility.
    """
    questions = dataset_data_v2.get("questions", [])

    # 1. Confirm current Phase 7B.6A v2 dataset has zero conflicting-evidence questions
    # because the cataloged documents contain zero genuine intra-document factual contradictions.
    conflict_questions = [
        q for q in questions
        if q.get("expected_answerability") == "conflicting_evidence"
    ]
    assert len(conflict_questions) == 0, (
        f"Current v2 dataset must contain 0 conflicting-evidence questions, but found: "
        f"{[q['question_id'] for q in conflict_questions]}"
    )

    # 2. Confirm EXP-18 is classified as answerable (symmetric vs public-key cryptography
    # represents distinct architectural paradigms, not a contradiction).
    exp_18 = next(q for q in questions if q["question_id"] == "EXP-18")
    assert exp_18["expected_answerability"] == "answerable"
    assert exp_18["question_type"] == "technical_definition"
    assert len(exp_18.get("required_facts", [])) == 2

    # 3. Contract for future legitimate conflicting-evidence examples:
    # Does NOT permanently prohibit future legitimate examples, but enforces that any
    # conflicting_evidence question must provide at least 2 conflicting propositions on the
    # exact same subject under identical conditions that are logically incompatible.
    for q in questions:
        if q.get("expected_answerability") == "conflicting_evidence":
            facts = q.get("required_facts", [])
            assert len(facts) >= 2, (
                f"Conflicting question {q['question_id']} must specify at least 2 competing propositions."
            )
            notes = q.get("annotation_notes", "")
            assert "is_genuine_contradiction" in notes or "contradiction" in notes.lower(), (
                f"Conflicting question {q['question_id']} must document genuine logical incompatibility."
            )
