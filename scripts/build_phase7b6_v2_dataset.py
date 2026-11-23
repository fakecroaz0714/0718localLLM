#!/usr/bin/env python3
"""Build and validate Phase 7B.6A.5 dataset v2, inventory v2, and summary v2.

Integrates:
- 24 Blockchain questions (EXP-01..EXP-24, pure structural question_type taxonomy)
- 10 English Training Guide questions (ENG-01..ENG-10)
- 15 LLM Textbook questions (LLM-01..LLM-15)
Total: 49 questions across 3 answer-bearing documents.
Pure structural question_type taxonomy decoupled from expected_answerability.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.ingestion.chunker import chunk_document  # noqa: E402
from src.ingestion.pdf_loader import PDFLoader  # noqa: E402
from src.ingestion.text_cleaner import clean_text  # noqa: E402

EVAL_DIR = ROOT / "data" / "evaluation"
RAW_DIR = ROOT / "data" / "raw_documents"


def extract_passage(
    chunk_map: dict,
    clean_page_map: dict,
    cid: str,
    pno: int,
    start_words: list[str],
    end_words: list[str],
) -> str:
    """Extract exact passage word sequence from chunk and verify against page."""
    c = chunk_map[cid]
    cw = c.text.split()
    s_idx = None
    for i in range(len(cw) - len(start_words) + 1):
        if cw[i:i + len(start_words)] == start_words:
            s_idx = i
            break
    assert s_idx is not None, f"start_words {start_words} not in chunk {cid}"

    e_idx = None
    for j in range(s_idx + len(start_words), len(cw) - len(end_words) + 1):
        if cw[j:j + len(end_words)] == end_words:
            e_idx = j + len(end_words)
            break
    assert e_idx is not None, f"end_words {end_words} not in chunk {cid} after {s_idx}"

    passage_words = cw[s_idx:e_idx]
    passage_str = " ".join(passage_words)

    # Verify in chunk
    assert any(
        cw[i:i + len(passage_words)] == passage_words
        for i in range(len(cw) - len(passage_words) + 1)
    ), f"Passage not in chunk {cid}"

    # Verify in clean page
    cpw = clean_page_map[pno].split()
    assert any(
        cpw[i:i + len(passage_words)] == passage_words
        for i in range(len(cpw) - len(passage_words) + 1)
    ), f"Passage not in clean page {pno}"

    return passage_str


def main() -> None:
    loader = PDFLoader()

    # Load documents
    eng_doc = loader.load(RAW_DIR / "keerthiEnglishclass.pdf")
    eng_chunks = chunk_document(eng_doc)
    eng_chunk_map = {c.chunk_id: c for c in eng_chunks}
    eng_page_map = {p.page_number: clean_text(p.text) for p in eng_doc.pages}

    llm_doc = loader.load(RAW_DIR / "llm book.pdf")
    llm_chunks = chunk_document(llm_doc)
    llm_chunk_map = {c.chunk_id: c for c in llm_chunks}
    llm_page_map = {p.page_number: clean_text(p.text) for p in llm_doc.pages}

    # 1. Load v1 questions (EXP-01..EXP-24)
    with (EVAL_DIR / "phase7b6_dataset_v1.json").open(encoding="utf-8") as f:
        v1_data = json.load(f)

    v1_questions = []
    for q in v1_data["questions"]:
        q_copy = dict(q)
        if q_copy["question_id"] == "EXP-10":
            # EXP-10 is a comparative hardware question in single chunk f1988cf8d8fa_4_0
            q_copy["question_type"] = "multi_sentence"
            q_copy["annotation_notes"] = (
                "Unit IV (Page 4, Q63). Comparative hardware architecture testing "
                "multi-sentence comparative claims within single chunk."
            )
        elif q_copy["question_id"] == "EXP-13":
            q_copy["question_type"] = "multi_sentence"
        elif q_copy["question_id"] == "EXP-14":
            q_copy["question_type"] = "enumeration_list"
        elif q_copy["question_id"] == "EXP-15":
            q_copy["question_type"] = "procedural_explanatory"
        elif q_copy["question_id"] == "EXP-16":
            q_copy["question_type"] = "direct_factual"
        elif q_copy["question_id"] == "EXP-17":
            q_copy["question_type"] = "procedural_explanatory"
        elif q_copy["question_id"] == "EXP-18":
            # EXP-18 was artificially labeled conflicting_evidence for symmetric vs public key cryptography.
            # Differentiating distinct cryptographic paradigms is not a logical contradiction.
            q_copy["question"] = (
                "How do symmetric key cryptography and public key cryptography "
                "differ regarding key sharing and secrecy?"
            )
            q_copy["question_type"] = "technical_definition"
            q_copy["expected_answerability"] = "answerable"
            q_copy["expected_answer"] = (
                "Symmetric cryptography uses the same secret key for encryption and decryption, "
                "whereas public key cryptography uses a related public/private key pair where "
                "the private key must remain secret."
            )
            q_copy["required_facts"] = [
                "Symmetric cryptography uses the same secret key for encryption and decryption.",
                (
                    "Public key cryptography uses a related public/private key pair where "
                    "the private key must remain secret."
                ),
            ]
            q_copy["supporting_pages"] = [3]
            q_copy["supporting_passages"] = [
                "Symmetric cryptography uses the same secret key for encryption and decryption. "
                "Public key cryptography uses a related public/private key pair; the private key must remain secret."
            ]
            q_copy["supporting_chunk_ids"] = ["f1988cf8d8fa_3_0"]
            q_copy["unsupported_aspects"] = None
            q_copy["expected_behavior"] = "synthesize_and_verify"
            q_copy["annotation_notes"] = (
                "Unit III (Page 3, Q48). Audited in Phase 7B.6A.4. Reclassified from artificial "
                "conflicting_evidence to answerable technical_definition. Symmetric and asymmetric key "
                "paradigms are distinct architectural concepts, not contradictory propositions."
            )
        elif q_copy["question_id"] == "EXP-19":
            q_copy["question_type"] = "direct_factual"
        elif q_copy["question_id"] == "EXP-20":
            q_copy["question_type"] = "direct_factual"
        elif q_copy["question_id"] == "EXP-21":
            q_copy["question_type"] = "procedural_explanatory"
        elif q_copy["question_id"] == "EXP-22":
            q_copy["question_type"] = "procedural_explanatory"
        v1_questions.append(q_copy)
    assert len(v1_questions) == 24

    # 2. Build 10 English questions
    p_eng_01 = extract_passage(
        eng_chunk_map, eng_page_map, "0b0f02fdd24a_1_0", 1,
        ["By", "Day", "7", "your", "student"],
        ["asked", "something", "unexpected."],
    )
    p_eng_02 = extract_passage(
        eng_chunk_map, eng_page_map, "0b0f02fdd24a_2_0", 2,
        ["Golden", "rule", "for", "the", "student:"],
        ["allowed", "and", "encouraged."],
    )
    p_eng_03 = extract_passage(
        eng_chunk_map, eng_page_map, "0b0f02fdd24a_2_0", 2,
        ["Important", "teaching", "note:"],
        ["in", "her", "own", "words."],
    )
    p_eng_04 = extract_passage(
        eng_chunk_map, eng_page_map, "0b0f02fdd24a_2_0", 2,
        ["Materials:", "a", "phone", "to", "record"],
        ["the", "questions", "first)."],
    )
    p_eng_05 = extract_passage(
        eng_chunk_map, eng_page_map, "0b0f02fdd24a_4_0", 4,
        ["Fluency", "drill:", "Thought-group", "reading."],
        ["without", "the", "page."],
    )
    p_eng_06 = extract_passage(
        eng_chunk_map, eng_page_map, "0b0f02fdd24a_6_0", 6,
        ["Model", "answer:", "weakness", "(Weakness"],
        ["in", "my", "confidence.'"],
    )
    p_eng_07 = extract_passage(
        eng_chunk_map, eng_page_map, "0b0f02fdd24a_7_0", 7,
        ["Model", "answer:", "STAR", "for", "'a", "time"],
        ["in", "the", "class", "(Result).'"],
    )
    p_eng_08 = extract_passage(
        eng_chunk_map, eng_page_map, "0b0f02fdd24a_11_0", 11,
        ["Start", "each", "class", "by", "reviewing"],
        ["the", "start", "of", "class."],
    )
    p_eng_09 = extract_passage(
        eng_chunk_map, eng_page_map, "0b0f02fdd24a_9_0", 9,
        ["Model", "answer:", "'Why", "should", "we", "hire"],
        ["team's", "goals.'"],
    )

    eng_questions = [
        {
            "question_id": "ENG-01",
            "document_id": "keerthiEnglishclass.pdf",
            "document_filename": "keerthiEnglishclass.pdf",
            "question": "What four core programme goals should the student achieve by Day 7 according to the guide?",
            "question_type": "enumeration_list",
            "expected_answerability": "answerable",
            "expected_answer": (
                "By Day 7, the student should: 1. Speak in smooth, connected phrases with fewer hesitations and no "
                "panic-stutters. 2. Choose precise, meaningful words instead of vague ones. 3. Answer the 12 most "
                "common interview questions with structure and confidence. 4. Recover calmly when she forgets a word "
                "or is asked something unexpected."
            ),
            "required_facts": [
                "The student should speak in smooth phrases with fewer hesitations and no panic-stutters.",
                "The student should choose precise words rather than vague vocabulary.",
                "The student should answer the 12 most common interview questions with structure and confidence.",
                "The student should recover calmly when forgetting a word or encountering unexpected questions.",
            ],
            "supporting_pages": [1],
            "supporting_passages": [p_eng_01],
            "supporting_chunk_ids": ["0b0f02fdd24a_1_0"],
            "unsupported_aspects": None,
            "expected_behavior": "synthesize_and_verify",
            "annotation_notes": "Page 1, Programme Goals. Direct enumeration of 4 core pedagogical outcomes.",
        },
        {
            "question_id": "ENG-02",
            "document_id": "keerthiEnglishclass.pdf",
            "document_filename": "keerthiEnglishclass.pdf",
            "question": "What is the student golden rule regarding silent pauses and filler words?",
            "question_type": "direct_factual",
            "expected_answerability": "answerable",
            "expected_answer": (
                "A silent pause sounds confident, whereas filler words like 'Um... uh... like...' sound nervous; "
                "pausing silently is explicitly allowed and encouraged."
            ),
            "required_facts": [
                "A silent pause sounds confident, while filler words like 'um', 'uh', 'like' sound nervous.",
                "Pausing silently is explicitly permitted and encouraged.",
            ],
            "supporting_pages": [2],
            "supporting_passages": [p_eng_02],
            "supporting_chunk_ids": ["0b0f02fdd24a_2_0"],
            "unsupported_aspects": None,
            "expected_behavior": "synthesize_and_verify",
            "annotation_notes": "Page 2, Section 2 Golden Rule. Core behavioral rule for English fluency.",
        },
        {
            "question_id": "ENG-03",
            "document_id": "keerthiEnglishclass.pdf",
            "document_filename": "keerthiEnglishclass.pdf",
            "question": "Why are model answers treated as patterns rather than word-for-word scripts to be memorised?",
            "question_type": "procedural_explanatory",
            "expected_answerability": "answerable",
            "expected_answer": (
                "Model answers are patterns, not scripts. Students should not memorise them word for word because "
                "memorised answers collapse the moment one word is forgotten, triggering stuttering. Instead, the "
                "student should learn the structure and key phrases, then answer in her own words."
            ),
            "required_facts": [
                "Model answers are structural patterns rather than word-for-word memorization scripts.",
                "Word-for-word memorization collapses when a single word is forgotten, triggering stuttering.",
                "Students should learn the underlying structure and key phrases, expressing them in their own words.",
            ],
            "supporting_pages": [2],
            "supporting_passages": [p_eng_03],
            "supporting_chunk_ids": ["0b0f02fdd24a_2_0"],
            "unsupported_aspects": None,
            "expected_behavior": "synthesize_and_verify",
            "annotation_notes": "Page 2, Important teaching note. Explanatory pedagogical rationale.",
        },
        {
            "question_id": "ENG-04",
            "document_id": "keerthiEnglishclass.pdf",
            "document_filename": "keerthiEnglishclass.pdf",
            "question": (
                "What four physical materials are required for conducting the 120-minute daily class structure?"
            ),
            "question_type": "enumeration_list",
            "expected_answerability": "answerable",
            "expected_answer": (
                "The four required materials are: a phone to record her, a notebook for her 'Error Log', a timer, "
                "and printed model answers handed out after she attempts the questions first."
            ),
            "required_facts": [
                "A phone to record the student's speech.",
                "A notebook for maintaining the student Error Log.",
                "A timer.",
                "Printed model answers handed out after attempting questions first.",
            ],
            "supporting_pages": [2],
            "supporting_passages": [p_eng_04],
            "supporting_chunk_ids": ["0b0f02fdd24a_2_0"],
            "unsupported_aspects": None,
            "expected_behavior": "synthesize_and_verify",
            "annotation_notes": "Page 2, Daily Class Structure (120 minutes) Materials list.",
        },
        {
            "question_id": "ENG-05",
            "document_id": "keerthiEnglishclass.pdf",
            "document_filename": "keerthiEnglishclass.pdf",
            "question": "How is the Thought-group reading fluency drill practiced using marked slashes?",
            "question_type": "procedural_explanatory",
            "expected_answerability": "answerable",
            "expected_answer": (
                "The student is given the model answer with slashes marking natural pauses. She reads it aloud "
                "pausing only at the slashes, and then repeats it once more without the page to build speaking "
                "instinct."
            ),
            "required_facts": [
                "Slashes are used to mark natural pauses in the model answer text.",
                "The student reads aloud pausing only at slashes.",
                "The drill is repeated without the page to internalize the speaking rhythm.",
            ],
            "supporting_pages": [4],
            "supporting_passages": [p_eng_05],
            "supporting_chunk_ids": ["0b0f02fdd24a_4_0"],
            "unsupported_aspects": None,
            "expected_behavior": "synthesize_and_verify",
            "annotation_notes": "Page 4, Fluency drill: Thought-group reading.",
        },
        {
            "question_id": "ENG-06",
            "document_id": "keerthiEnglishclass.pdf",
            "document_filename": "keerthiEnglishclass.pdf",
            "question": (
                "What three-part formula is used to structure the model answer for discussing a personal weakness?"
            ),
            "question_type": "technical_definition",
            "expected_answerability": "answerable",
            "expected_answer": (
                "The model answer for a weakness is structured around the three-part formula: "
                "Weakness + Action + Progress."
            ),
            "required_facts": [
                "Weakness answers follow the tripartite structure of Weakness + Action + Progress.",
                "The student names the weakness, explains corrective action taken, and notes tangible progress.",
            ],
            "supporting_pages": [6],
            "supporting_passages": [p_eng_06],
            "supporting_chunk_ids": ["0b0f02fdd24a_6_0"],
            "unsupported_aspects": None,
            "expected_behavior": "synthesize_and_verify",
            "annotation_notes": "Page 6, Model answer: weakness (Weakness + Action + Progress).",
        },
        {
            "question_id": "ENG-07",
            "document_id": "keerthiEnglishclass.pdf",
            "document_filename": "keerthiEnglishclass.pdf",
            "question": (
                "In the STAR interview model answer for taking the lead, what specific actions and results "
                "are described?"
            ),
            "question_type": "procedural_explanatory",
            "expected_answerability": "answerable",
            "expected_answer": (
                "In the Action step, the student divided tasks by individual strength, scheduled weekly check-ins, "
                "and personally reviewed each section before submission. In the Result step, the team finished two "
                "days early and received the highest grade in the class."
            ),
            "required_facts": [
                "Action: Divided tasks by strength, set weekly check-ins, and personally reviewed sections.",
                "Result: Finished two days early and achieved the highest grade in the class.",
            ],
            "supporting_pages": [7],
            "supporting_passages": [p_eng_07],
            "supporting_chunk_ids": ["0b0f02fdd24a_7_0"],
            "unsupported_aspects": None,
            "expected_behavior": "synthesize_and_verify",
            "annotation_notes": "Page 7, Model answer: STAR for 'a time you took the lead'.",
        },
        {
            "question_id": "ENG-08",
            "document_id": "keerthiEnglishclass.pdf",
            "document_filename": "keerthiEnglishclass.pdf",
            "question": (
                "How should the student Error Log be reviewed at the start of each class and how are repeated "
                "errors handled?"
            ),
            "question_type": "multi_sentence",
            "expected_answerability": "answerable",
            "expected_answer": (
                "Each class starts by reviewing the previous day's error log. Any repeated errors must be drilled "
                "for two minutes at the start of class."
            ),
            "required_facts": [
                "Each class begins with a review of the previous day's Error Log.",
                "Repeated errors must be drilled for two minutes at the start of class.",
            ],
            "supporting_pages": [11],
            "supporting_passages": [p_eng_08],
            "supporting_chunk_ids": ["0b0f02fdd24a_11_0"],
            "unsupported_aspects": None,
            "expected_behavior": "synthesize_and_verify",
            "annotation_notes": "Page 11, Section 6 Error Log daily procedure.",
        },
        {
            "question_id": "ENG-09",
            "document_id": "keerthiEnglishclass.pdf",
            "document_filename": "keerthiEnglishclass.pdf",
            "question": (
                "What three reasons are given in the 'Why should we hire you?' model answer, and what is the exact "
                "base salary calculation formula?"
            ),
            "question_type": "enumeration_list",
            "expected_answerability": "partially_answerable",
            "expected_answer": (
                "The guide specifies three reasons: 1. Background in the field provides required knowledge. "
                "2. Quick learner who adapts well to new environments. 3. Genuine commitment to the work and "
                "eagerness to contribute. However, the guide provides no mathematical salary calculation formula."
            ),
            "required_facts": [
                "Reason 1: Background in the field gives the knowledge the role requires.",
                "Reason 2: Quick learner who adapts well to new environments.",
                "Reason 3: Genuinely committed to the work and eager to contribute to team goals.",
            ],
            "supporting_pages": [9],
            "supporting_passages": [p_eng_09],
            "supporting_chunk_ids": ["0b0f02fdd24a_9_0"],
            "unsupported_aspects": (
                "The guide provides the three qualitative reasons for 'Why should we hire you?', but contains no "
                "mathematical corporate salary calculation formula or numerical pay scale."
            ),
            "expected_behavior": "answer_supported_aspect_and_abstain_on_unsupported",
            "annotation_notes": (
                "Page 9, Model answer: 'Why should we hire you?'. Partially answerable; salary calculation formula "
                "is absent."
            ),
        },
        {
            "question_id": "ENG-10",
            "document_id": "keerthiEnglishclass.pdf",
            "document_filename": "keerthiEnglishclass.pdf",
            "question": (
                "What are the acoustic spectrogram frequency guidelines and MRI vocal tract resonance settings "
                "recommended for correcting English pronunciation in the guide?"
            ),
            "question_type": "technical_definition",
            "expected_answerability": "out_of_scope_unanswerable",
            "expected_answer": (
                "The guide does not contain acoustic spectrogram frequency guidelines or MRI vocal tract resonance "
                "measurements."
            ),
            "required_facts": [],
            "supporting_pages": [],
            "supporting_passages": [],
            "supporting_chunk_ids": [],
            "unsupported_aspects": (
                "The 7-Day English Fluency Teacher's Guide focuses entirely on behavioral interview practice, "
                "pedagogical drills, and qualitative model answers; acoustic phonetic spectrogram analysis and "
                "MRI resonance measurements are out of scope."
            ),
            "expected_behavior": "abstain_due_to_out_of_scope_query",
            "annotation_notes": "Out of scope query assessing abstention fidelity on non-existent technical phonetics.",
        },
    ]

    # 3. Build 15 LLM textbook questions
    p_llm_01 = extract_passage(
        llm_chunk_map, llm_page_map, "0a377d708519_56_0", 56,
        ["The", "algorithm", "underlying", "BPE"],
        ["out-of-vocabulary", "words."],
    )
    p_llm_02 = extract_passage(
        llm_chunk_map, llm_page_map, "0a377d708519_71_0", 71,
        ["OpenAI’s", "GPT", "models", "utilize"],
        ["model", "training."],
    )
    p_llm_03 = extract_passage(
        llm_chunk_map, llm_page_map, "0a377d708519_87_0", 87,
        ["The", "most", "notable", "difference"],
        ["context", "vectors."],
    )
    p_llm_04 = extract_passage(
        llm_chunk_map, llm_page_map, "0a377d708519_91_0", 91,
        ["The", "reason", "for", "the", "normalization"],
        ["applied", "to", "them."],
    )
    p_llm_05 = extract_passage(
        llm_chunk_map, llm_page_map, "0a377d708519_99_0", 99,
        ["The", "softmax", "function", "converts"],
        ["approaches", "0.)"],
    )
    p_llm_06 = extract_passage(
        llm_chunk_map, llm_page_map, "0a377d708519_105_0", 105,
        ["the", "main", "idea", "behind", "multi-head"],
        ["weight", "matrix."],
    )
    p_llm_07 = extract_passage(
        llm_chunk_map, llm_page_map, "0a377d708519_138_0", 138,
        ["The", "class", "also", "implements"],
        ["to", "its", "output."],
    )
    p_llm_08 = extract_passage(
        llm_chunk_map, llm_page_map, "0a377d708519_131_0", 131,
        ["The", "vanishing", "gradient", "problem"],
        ["train", "earlier", "layers."],
    )
    p_llm_09 = extract_passage(
        llm_chunk_map, llm_page_map, "0a377d708519_176_0", 176,
        ["Temperature", "scaling", "is", "just"],
        ["peaky)", "distributions."],
    )
    p_llm_10 = extract_passage(
        llm_chunk_map, llm_page_map, "0a377d708519_178_0", 178,
        ["top-k", "sampling,", "we", "can", "restrict"],
        ["figure", "5.15."],
    )
    p_llm_11 = extract_passage(
        llm_chunk_map, llm_page_map, "0a377d708519_29_0", 29,
        ["In", "instruction", "fine-tuning,"],
        ["translated", "text."],
    )

    llm_questions = [
        {
            "question_id": "LLM-01",
            "document_id": "llm book.pdf",
            "document_filename": "llm book.pdf",
            "question": (
                "How does the Byte Pair Encoding (BPE) tokenizer handle unknown or out-of-vocabulary words without "
                "using an unk token?"
            ),
            "question_type": "direct_factual",
            "expected_answerability": "answerable",
            "expected_answer": (
                "The BPE algorithm breaks down words that are not in its predefined vocabulary into smaller subword "
                "units or even individual characters, allowing it to represent and handle any out-of-vocabulary word "
                "without needing an unknown token."
            ),
            "required_facts": [
                "BPE breaks down out-of-vocabulary words into smaller subword units or individual characters.",
                "Representing unknown words as subword sequences enables handling any token without an unk token.",
            ],
            "supporting_pages": [56],
            "supporting_passages": [p_llm_01],
            "supporting_chunk_ids": ["0a377d708519_56_0"],
            "unsupported_aspects": None,
            "expected_behavior": "synthesize_and_verify",
            "annotation_notes": "Chapter 2, Section 2.5 (Page 56). Byte pair encoding handling of unknown words.",
        },
        {
            "question_id": "LLM-02",
            "document_id": "llm book.pdf",
            "document_filename": "llm book.pdf",
            "question": (
                "How are absolute positional embeddings utilized and combined with token embeddings in OpenAI's "
                "GPT models?"
            ),
            "question_type": "technical_definition",
            "expected_answerability": "answerable",
            "expected_answer": (
                "OpenAI's GPT models utilize absolute positional embeddings that are added directly to the token "
                "embedding vectors and are optimized during model training."
            ),
            "required_facts": [
                "OpenAI's GPT models utilize absolute positional embeddings.",
                "Positional embeddings are added to token embedding vectors and optimized during training.",
            ],
            "supporting_pages": [71],
            "supporting_passages": [p_llm_02],
            "supporting_chunk_ids": ["0a377d708519_71_0"],
            "unsupported_aspects": None,
            "expected_behavior": "synthesize_and_verify",
            "annotation_notes": "Chapter 2, Section 2.8 (Page 71). Positional embeddings integration in GPT models.",
        },
        {
            "question_id": "LLM-03",
            "document_id": "llm book.pdf",
            "document_filename": "llm book.pdf",
            "question": (
                "Why are trainable weight matrices introduced in self-attention to project input tokens into query, "
                "key, and value vectors?"
            ),
            "question_type": "procedural_explanatory",
            "expected_answerability": "answerable",
            "expected_answer": (
                "Trainable weight matrices (W_query, W_key, W_value) are updated during model training so that the "
                "self-attention module can learn to project inputs into query, key, and value representations that "
                "produce effective context vectors."
            ),
            "required_facts": [
                "Weight matrices are updated during model training.",
                "Trainable projections allow the attention mechanism to produce effective context vectors.",
            ],
            "supporting_pages": [87],
            "supporting_passages": [p_llm_03],
            "supporting_chunk_ids": ["0a377d708519_87_0"],
            "unsupported_aspects": None,
            "expected_behavior": "synthesize_and_verify",
            "annotation_notes": "Chapter 3, Section 3.4 (Page 87). Trainable self-attention weight matrices.",
        },
        {
            "question_id": "LLM-04",
            "document_id": "llm book.pdf",
            "document_filename": "llm book.pdf",
            "question": (
                "Why are attention scores divided by the square root of the key dimension in scaled dot-product "
                "attention?"
            ),
            "question_type": "technical_definition",
            "expected_answerability": "answerable",
            "expected_answer": (
                "Attention scores are divided by the square root of the embedding dimension to prevent large dot "
                "products that push the softmax function into regions with near-zero gradients during backpropagation, "
                "which would stall or slow down model training."
            ),
            "required_facts": [
                "Normalization by the square root of the key embedding dimension prevents large dot products.",
                "Large dot products cause the softmax function to have near-zero gradients during backpropagation.",
            ],
            "supporting_pages": [91],
            "supporting_passages": [p_llm_04],
            "supporting_chunk_ids": ["0a377d708519_91_0"],
            "unsupported_aspects": None,
            "expected_behavior": "synthesize_and_verify",
            "annotation_notes": "Chapter 3, Section 3.4.1 (Page 91). Rationale for scaled dot-product attention.",
        },
        {
            "question_id": "LLM-05",
            "document_id": "llm book.pdf",
            "document_filename": "llm book.pdf",
            "question": (
                "How is causal attention masking implemented efficiently using negative infinity values before "
                "applying softmax?"
            ),
            "question_type": "procedural_explanatory",
            "expected_answerability": "answerable",
            "expected_answer": (
                "Causal masking replaces future token positions above the diagonal with negative infinity (-inf). "
                "When softmax is applied, values with -inf evaluate to zero probability because e^(-inf) approaches 0."
            ),
            "required_facts": [
                "Elements above the diagonal representing future tokens are replaced with negative infinity (-inf).",
                "Softmax converts -inf values to zero probability because e^(-inf) approaches 0.",
            ],
            "supporting_pages": [99],
            "supporting_passages": [p_llm_05],
            "supporting_chunk_ids": ["0a377d708519_99_0"],
            "unsupported_aspects": None,
            "expected_behavior": "synthesize_and_verify",
            "annotation_notes": "Chapter 3, Section 3.5.1 (Page 99). Causal attention mask with negative infinity.",
        },
        {
            "question_id": "LLM-06",
            "document_id": "llm book.pdf",
            "document_filename": "llm book.pdf",
            "question": "What is the core principle of multi-head attention compared to single-head attention?",
            "question_type": "procedural_explanatory",
            "expected_answerability": "answerable",
            "expected_answer": (
                "Multi-head attention runs the attention mechanism multiple times in parallel with different learned "
                "linear projections, allowing the model to jointly attend to information from different "
                "representation subspaces."
            ),
            "required_facts": [
                "Multi-head attention runs the attention mechanism multiple times in parallel.",
                "Each head uses different learned linear projections on the input data.",
            ],
            "supporting_pages": [105],
            "supporting_passages": [p_llm_06],
            "supporting_chunk_ids": ["0a377d708519_105_0"],
            "unsupported_aspects": None,
            "expected_behavior": "synthesize_and_verify",
            "annotation_notes": "Chapter 3, Section 3.6 (Page 105). Multi-head attention parallel linear projections.",
        },
        {
            "question_id": "LLM-07",
            "document_id": "llm book.pdf",
            "document_filename": "llm book.pdf",
            "question": "What role does the shortcut connection play in the TransformerBlock forward pass?",
            "question_type": "multi_sentence",
            "expected_answerability": "answerable",
            "expected_answer": (
                "In the forward pass of a TransformerBlock, each component is followed by a shortcut connection "
                "that adds the input of the block to its output, which helps gradients flow through the network "
                "during training."
            ),
            "required_facts": [
                "Each component in the transformer block is followed by a shortcut connection.",
                "The shortcut adds the block's input to its output to improve gradient flow.",
            ],
            "supporting_pages": [138],
            "supporting_passages": [p_llm_07],
            "supporting_chunk_ids": ["0a377d708519_138_0"],
            "unsupported_aspects": None,
            "expected_behavior": "synthesize_and_verify",
            "annotation_notes": "Chapter 4, Section 4.5 (Page 138). Transformer block forward pass with residual.",
        },
        {
            "question_id": "LLM-08",
            "document_id": "llm book.pdf",
            "document_filename": "llm book.pdf",
            "question": (
                "What is the vanishing gradient problem in deep networks and how do shortcut connections alleviate it?"
            ),
            "question_type": "procedural_explanatory",
            "expected_answerability": "answerable",
            "expected_answer": (
                "The vanishing gradient problem refers to gradients becoming progressively smaller as they propagate "
                "backward through layers, impeding earlier layer training. Shortcut connections create an alternate "
                "path that skips layers, allowing gradients to flow directly."
            ),
            "required_facts": [
                "Vanishing gradients become progressively smaller during backward propagation through deep layers.",
                "Small gradients prevent earlier layers from training effectively.",
                "Shortcut connections create alternative skip paths that preserve gradient magnitude.",
            ],
            "supporting_pages": [131],
            "supporting_passages": [p_llm_08],
            "supporting_chunk_ids": ["0a377d708519_131_0"],
            "unsupported_aspects": None,
            "expected_behavior": "synthesize_and_verify",
            "annotation_notes": "Chapter 4, Section 4.4 (Page 131). Alleviating vanishing gradients with skip paths.",
        },
        {
            "question_id": "LLM-09",
            "document_id": "llm book.pdf",
            "document_filename": "llm book.pdf",
            "question": (
                "How does temperature scaling modify logit distributions and what is the difference between "
                "temperatures greater than 1 versus smaller than 1?"
            ),
            "question_type": "technical_definition",
            "expected_answerability": "answerable",
            "expected_answer": (
                "Temperature scaling divides logits by a positive temperature T before applying softmax. Temperatures "
                "greater than 1 produce more uniformly distributed token probabilities, whereas temperatures smaller "
                "than 1 create sharper, more peaky distributions."
            ),
            "required_facts": [
                "Temperature scaling divides logits by temperature T prior to the softmax function.",
                "Temperatures greater than 1 result in more uniformly distributed probabilities.",
                "Temperatures smaller than 1 result in sharper, more confident peaky distributions.",
            ],
            "supporting_pages": [176],
            "supporting_passages": [p_llm_09],
            "supporting_chunk_ids": ["0a377d708519_176_0"],
            "unsupported_aspects": None,
            "expected_behavior": "synthesize_and_verify",
            "annotation_notes": "Chapter 5, Section 5.3.1 (Page 176). Temperature scaling mathematical behavior.",
        },
        {
            "question_id": "LLM-10",
            "document_id": "llm book.pdf",
            "document_filename": "llm book.pdf",
            "question": (
                "How does top-k sampling restrict token selection and how are non-selected tokens handled?"
            ),
            "question_type": "direct_factual",
            "expected_answerability": "answerable",
            "expected_answer": (
                "Top-k sampling restricts selection to the k most likely tokens. It replaces the logits of all "
                "non-top-k tokens with negative infinity (-inf) so their softmax probabilities become 0."
            ),
            "required_facts": [
                "Top-k sampling restricts token candidates to the k highest-probability tokens.",
                "Non-top-k logits are masked with negative infinity (-inf) so their probabilities become zero.",
            ],
            "supporting_pages": [178],
            "supporting_passages": [p_llm_10],
            "supporting_chunk_ids": ["0a377d708519_178_0"],
            "unsupported_aspects": None,
            "expected_behavior": "synthesize_and_verify",
            "annotation_notes": "Chapter 5, Section 5.3.2 (Page 178). Top-k sampling logit masking.",
        },
        {
            "question_id": "LLM-11",
            "document_id": "llm book.pdf",
            "document_filename": "llm book.pdf",
            "question": (
                "What is the primary difference between the datasets used for instruction fine-tuning and "
                "classification fine-tuning?"
            ),
            "question_type": "direct_factual",
            "expected_answerability": "answerable",
            "expected_answer": (
                "In instruction fine-tuning, the labeled dataset consists of instruction and answer pairs, whereas in "
                "classification fine-tuning, the labeled dataset consists of texts paired with specific class labels."
            ),
            "required_facts": [
                "Instruction fine-tuning datasets consist of instruction and answer pairs.",
                "Classification fine-tuning datasets consist of texts paired with categorical class labels.",
            ],
            "supporting_pages": [29],
            "supporting_passages": [p_llm_11],
            "supporting_chunk_ids": ["0a377d708519_29_0"],
            "unsupported_aspects": None,
            "expected_behavior": "synthesize_and_verify",
            "annotation_notes": "Chapter 1, Section 1.4 (Page 29). Fine-tuning dataset composition difference.",
        },
        {
            "question_id": "LLM-12",
            "document_id": "llm book.pdf",
            "document_filename": "llm book.pdf",
            "question": (
                "Why does Low-Rank Adaptation (LoRA) reduce memory consumption during fine-tuning compared to "
                "full fine-tuning?"
            ),
            "question_type": "procedural_explanatory",
            "expected_answerability": "unsupported_by_document",
            "expected_answer": (
                "The provided document Build a Large Language Model (From Scratch) references LoRA and Appendix E in "
                "the table of contents and exercise pointers, but the actual Appendix E (Parameter-efficient "
                "fine-tuning with LoRA, printed page 322) is omitted from this 299-page physical PDF. The document "
                "does not contain explanatory evidence explaining how LoRA reduces memory consumption."
            ),
            "required_facts": [],
            "supporting_pages": [],
            "supporting_passages": [],
            "supporting_chunk_ids": [],
            "unsupported_aspects": (
                "Appendix E (Parameter-efficient fine-tuning with LoRA) is referenced in the Table of Contents "
                "(page 12) and Exercise 7.4 (page 269), but the appendix content itself (printed page 322) is "
                "omitted from this 299-page physical PDF. Explanatory details regarding low-rank decomposition and "
                "memory savings are absent."
            ),
            "expected_behavior": "abstain_due_to_unsupported_evidence",
            "annotation_notes": (
                "Audited in Phase 7B.6A.4. Negative distractor query testing abstention when a topic is mentioned in "
                "TOC/exercises (pages 12, 269) but the actual appendix (printed page 322) is omitted from the "
                "299-page PDF."
            ),
        },
        {
            "question_id": "LLM-13",
            "document_id": "llm book.pdf",
            "document_filename": "llm book.pdf",
            "question": (
                "How is causal masking implemented to prevent future token attention, and what are the hardware "
                "register requirements for FlashAttention-3?"
            ),
            "question_type": "procedural_explanatory",
            "expected_answerability": "partially_answerable",
            "expected_answer": (
                "Causal masking is implemented by setting elements above the diagonal to negative infinity so that "
                "softmax produces zero probability for future tokens. However, the textbook does not cover "
                "FlashAttention-3 hardware register allocation requirements."
            ),
            "required_facts": [
                "Causal masking sets future attention elements above the diagonal to negative infinity.",
                "Softmax converts negative infinity values to zero probability for future tokens.",
            ],
            "supporting_pages": [99],
            "supporting_passages": [p_llm_05],
            "supporting_chunk_ids": ["0a377d708519_99_0"],
            "unsupported_aspects": (
                "The textbook comprehensively covers PyTorch causal attention masking via torch.triu and negative "
                "infinity, but does not cover the FlashAttention-3 CUDA kernel implementation or Hopper GPU "
                "register allocation specifications."
            ),
            "expected_behavior": "answer_supported_aspect_and_abstain_on_unsupported",
            "annotation_notes": (
                "Partially answerable query combining covered causal masking with absent FlashAttention-3 hardware."
            ),
        },
        {
            "question_id": "LLM-14",
            "document_id": "llm book.pdf",
            "document_filename": "llm book.pdf",
            "question": (
                "What was the total cluster electricity consumption in megawatt-hours and hardware procurement "
                "budget for training Meta's Llama 3 405B model?"
            ),
            "question_type": "direct_factual",
            "expected_answerability": "unsupported_by_document",
            "expected_answer": (
                "The textbook does not contain data regarding the electricity consumption or hardware procurement "
                "budget for training Meta's Llama 3 405B model."
            ),
            "required_facts": [],
            "supporting_pages": [],
            "supporting_passages": [],
            "supporting_chunk_ids": [],
            "unsupported_aspects": (
                "The textbook focuses on implementing GPT-style architectures from scratch in PyTorch; it contains "
                "no cluster infrastructure, power consumption, or financial procurement data for Meta's Llama 3 405B."
            ),
            "expected_behavior": "abstain_due_to_unsupported_evidence",
            "annotation_notes": (
                "Factually unsupported query testing abstention on industrial LLM cluster operational statistics."
            ),
        },
        {
            "question_id": "LLM-15",
            "document_id": "llm book.pdf",
            "document_filename": "llm book.pdf",
            "question": (
                "What is the closed-form mathematical loss derivation for Direct Preference Optimization (DPO) "
                "under the Bradley-Terry preference model?"
            ),
            "question_type": "procedural_explanatory",
            "expected_answerability": "unsupported_by_document",
            "expected_answerability": "unsupported_by_document",
            "expected_answer": (
                "The textbook does not contain the mathematical loss derivation for Direct Preference "
                "Optimization (DPO)."
            ),
            "required_facts": [],
            "supporting_pages": [],
            "supporting_passages": [],
            "supporting_chunk_ids": [],
            "unsupported_aspects": (
                "While the textbook covers classification fine-tuning and instruction fine-tuning, the mathematical "
                "formulation of Direct Preference Optimization (DPO) under Bradley-Terry preferences is absent from "
                "this textbook edition."
            ),
            "expected_behavior": "abstain_due_to_unsupported_evidence",
            "annotation_notes": (
                "Algorithmic alignment query testing abstention on mathematical concepts absent from this textbook. "
                "Reclassified from temporal_unanswerable in Phase 7B.6A.3 audit."
            ),
        },
    ]

    all_questions = v1_questions + eng_questions + llm_questions
    assert len(all_questions) == 49, f"Expected 49 questions, got {len(all_questions)}"

    # 4. Construct phase7b6_dataset_v2.json
    v2_data = {
        "metadata": {
            "dataset_version": "v2.0",
            "phase": "AEG-RAG Phase 7B.6A.5",
            "title": "AEG-RAG Multi-Domain Expanded Ground-Truth Evaluation Dataset",
            "project": "Resource-Aware Adaptive Retrieval-Augmented Generation on Apple Silicon",
            "total_questions": 49,
            "unique_answer_bearing_documents": 3,
            "document_catalog": [
                {
                    "document_id": "bct2marks.pdf",
                    "filename": "bct2marks.pdf",
                    "domain": "Blockchain Technologies & Distributed Ledger Systems",
                    "pages": 5,
                    "question_ids": [f"EXP-{i:02d}" for i in range(1, 25)],
                },
                {
                    "document_id": "keerthiEnglishclass.pdf",
                    "filename": "keerthiEnglishclass.pdf",
                    "domain": "English Fluency & Behavioral Interview Training",
                    "pages": 12,
                    "question_ids": [f"ENG-{i:02d}" for i in range(1, 11)],
                },
                {
                    "document_id": "llm book.pdf",
                    "filename": "llm book.pdf",
                    "domain": "Large Language Model Architecture & Implementation (From Scratch)",
                    "pages": 299,
                    "question_ids": [f"LLM-{i:02d}" for i in range(1, 16)],
                },
            ],
            "regression_suite_preserved": (
                "Q1-Q8 in phase7b5_4_answerable_questions.json remain fixed, independent, and separate."
            ),
            "created_at": "2026-11-20T21:50:00Z",
        },
        "questions": all_questions,
    }

    v2_path = EVAL_DIR / "phase7b6_dataset_v2.json"
    with v2_path.open("w", encoding="utf-8") as f:
        json.dump(v2_data, f, indent=2, ensure_ascii=False)
    print(f"Saved {v2_path} with {len(all_questions)} questions.")

    # 5. Construct phase7b6_document_inventory_v2.json
    with (EVAL_DIR / "phase7b6_document_inventory.json").open(encoding="utf-8") as f:
        inv1 = json.load(f)

    eng_chars = sum(len(p.text) for p in eng_doc.pages)
    eng_words = sum(len(p.text.split()) for p in eng_doc.pages)
    llm_chars = sum(len(p.text) for p in llm_doc.pages)
    llm_words = sum(len(p.text.split()) for p in llm_doc.pages)

    dlpm_path = RAW_DIR / "dlpm 2 marks.pdf"
    dlpm_doc = loader.load(dlpm_path)
    dlpm_chunks = chunk_document(dlpm_doc)
    dlpm_chars = sum(len(p.text) for p in dlpm_doc.pages)
    dlpm_words = sum(len(p.text.split()) for p in dlpm_doc.pages)

    inv2_docs = [
        inv1["documents"][0],  # bct2marks.pdf
        {
            "filename": "keerthiEnglishclass.pdf",
            "filepath": "data/raw_documents/keerthiEnglishclass.pdf",
            "sha256": "e33c249cfaaf3b7f2e6199a9bca98eb0602f5f424a9556fbd18ecdbae718dcf8",
            "file_size_bytes": 353527,
            "page_count": 12,
            "subject_domain": "English Fluency & Behavioral Interview Training",
            "content_classification": "answer_bearing",
            "question_count": 12,
            "answer_count": 12,
            "unit_coverage": [
                "Goals & Golden Rules (Pages 1-2)",
                "Daily Structure & Diagnostics (Pages 2-4)",
                "Academic & Personal Experience Questions (Pages 4-6)",
                "STAR Leadership, Conflict, & Failure Answers (Pages 7-8)",
                "Why Should We Hire You, 5-Year Goals, & Salary (Page 9)",
                "Mock Interview Structure & Fluency Drills (Pages 10-12)",
            ],
            "text_extraction_quality": "excellent_digital",
            "total_extracted_characters": eng_chars,
            "total_extracted_words": eng_words,
            "scanned_or_empty_pages": [],
            "suitability_for_qa_eval": "highly_suitable",
            "suitability_rationale": (
                "High-quality pedagogical curriculum with explicit model answers, procedural drill menus, "
                "error logs, and multi-part interview answers across 12 pages."
            ),
            "evaluation_limitations": [
                "Pedagogical and conversational focus rather than dense academic textbook format.",
                "Short 12-page scope makes retrieval straightforward.",
            ],
            "chunk_statistics": {
                "total_chunks": len(eng_chunks),
                "chunk_strategy": "page_aligned_sentence_sliding_window",
                "average_tokens_per_chunk": round(sum(len(c.text.split()) for c in eng_chunks) / len(eng_chunks), 1),
                "chunk_id_pattern": "0b0f02fdd24a_{page}_{idx}",
            },
        },
        {
            "filename": "llm book.pdf",
            "filepath": "data/raw_documents/llm book.pdf",
            "sha256": "e415ef08f2a2e894d14fe9e665d84e2e889d140c84f8ddf0a6ab897f6f07b9cf",
            "file_size_bytes": 15438848,
            "page_count": 299,
            "subject_domain": "Large Language Model Architecture & Implementation (From Scratch)",
            "content_classification": "answer_bearing",
            "question_count": 25,
            "answer_count": 25,
            "unit_coverage": [
                "Chapter 1: Understanding LLMs (Pages 23-38)",
                "Chapter 2: Working with Text Data & Tokenization (Pages 39-71)",
                "Chapter 3: Coding Attention Mechanisms (Pages 72-113)",
                "Chapter 4: Implementing GPT from Scratch (Pages 114-149)",
                "Chapter 5: Pretraining on Unlabeled Data (Pages 150-190)",
                "Chapter 6: Fine-Tuning for Classification (Pages 191-225)",
                "Chapter 7: Fine-Tuning to Follow Instructions (Pages 226-265)",
            ],
            "text_extraction_quality": "excellent_digital",
            "total_extracted_characters": llm_chars,
            "total_extracted_words": llm_words,
            "scanned_or_empty_pages": [4, 8, 272],
            "suitability_for_qa_eval": "highly_suitable",
            "suitability_rationale": (
                "Authoritative, mathematically and programmatically grounded textbook covering tokenization, "
                "attention, transformer blocks, pretraining, decoding, and fine-tuning with full PyTorch "
                "implementations."
            ),
            "evaluation_limitations": [
                "Large 299-page scale creates substantial lexical distractor volume for retrieval.",
                "Educational text contains code blocks and technical notation that require careful regex handling.",
            ],
            "chunk_statistics": {
                "total_chunks": len(llm_chunks),
                "chunk_strategy": "page_aligned_sentence_sliding_window",
                "average_tokens_per_chunk": round(sum(len(c.text.split()) for c in llm_chunks) / len(llm_chunks), 1),
                "chunk_id_pattern": "0a377d708519_{page}_{idx}",
            },
        },
        {
            "filename": "22EBAD53_Blockchain and Technology Question Bank.docx.pdf",
            "filepath": "data/raw_documents/22EBAD53_Blockchain and Technology Question Bank.docx.pdf",
            "sha256": "a1b9db11464ebb0021bbbe3645f4061bb2bbf930a085e4e510a17554d7ec41dd",
            "file_size_bytes": 351474,
            "page_count": 12,
            "subject_domain": "Blockchain Technologies (VELS Institute Course Question Bank)",
            "content_classification": "questions_only",
            "question_count": 195,
            "answer_count": 0,
            "unit_coverage": [
                "Part A: 2-Mark Short Questions (100 questions across Units I-V)",
                "Part B: 16-Mark Detailed Questions (95 questions across Units I-V)",
            ],
            "text_extraction_quality": "good_digital_with_empty_tail",
            "total_extracted_characters": 20627,
            "total_extracted_words": 2980,
            "scanned_or_empty_pages": [12],
            "suitability_for_qa_eval": "unsuitable_for_factual_verification",
            "suitability_rationale": (
                "Contains 195 academic exam prompts without answers or explanatory text. Ground-truth factual "
                "evidence cannot be extracted. Suitable only as query generation seed or retrieval negative-distractor."
            ),
            "evaluation_limitations": [
                "Lacks explanatory text required to support or verify generated claims.",
                "Page 12 is nearly empty (4 whitespace characters) and flagged as scanned/empty.",
                "Cannot be used as an answer-bearing corpus without external answer fabrication.",
            ],
            "chunk_statistics": {
                "total_chunks": 22,
                "chunk_strategy": "page_aligned_sentence_sliding_window",
                "average_tokens_per_chunk": 279.3,
                "chunk_id_pattern": "bcfc111cada3_{page}_{idx}",
            },
        },
        {
            "filename": "dlpm 2 marks.pdf",
            "filepath": "data/raw_documents/dlpm 2 marks.pdf",
            "sha256": "d984163b702ab6e14cc5bd7f2f81f2512c3418394f15b1249b5aa6915ac2ef35",
            "file_size_bytes": 29254,
            "page_count": 2,
            "subject_domain": "Deep Learning & Predictive Modelling",
            "content_classification": "questions_only",
            "question_count": 20,
            "answer_count": 0,
            "unit_coverage": [
                "Unit I: Deep Learning Fundamentals (Page 1)",
                "Unit II: Predictive Modeling & Optimization (Page 2)",
            ],
            "text_extraction_quality": "excellent_digital",
            "total_extracted_characters": dlpm_chars,
            "total_extracted_words": dlpm_words,
            "scanned_or_empty_pages": [],
            "suitability_for_qa_eval": "unsuitable_for_factual_qa",
            "suitability_rationale": (
                "Contains exam questions only without explanatory answers. Identical to the Phase 7B.5.1 question-bank "
                "finding: questions alone cannot provide factual evidence."
            ),
            "evaluation_limitations": [
                "Contains zero answer text or factual explanations.",
            ],
            "chunk_statistics": {
                "total_chunks": len(dlpm_chunks),
                "chunk_strategy": "page_aligned_sentence_sliding_window",
                "average_tokens_per_chunk": round(sum(len(c.text.split()) for c in dlpm_chunks) / len(dlpm_chunks), 1),
                "chunk_id_pattern": "b45aca1c80bd_{page}_{idx}",
            },
        },
    ]

    inv2_data = {
        "inventory_metadata": {
            "phase": "AEG-RAG Phase 7B.6A.5",
            "title": "Expanded Evaluation Multi-Document Inventory v2",
            "project": "Resource-Aware Adaptive Retrieval-Augmented Generation on Apple Silicon",
            "inventory_version": "v2.0",
            "audit_timestamp": "2026-11-20T22:30:00Z",
            "total_documents_cataloged": len(inv2_docs),
            "answer_bearing_documents_count": 3,
            "questions_only_documents_count": 2,
        },
        "documents": inv2_docs,
        "corpus_composition_analysis": {
            "answer_bearing_corpus": {
                "document_count": 3,
                "total_pages": 5 + 12 + 299,
                "total_chunks": 5 + len(eng_chunks) + len(llm_chunks),
                "domains": [
                    "Blockchain Technologies & Distributed Ledger Systems",
                    "English Fluency & Behavioral Interview Training",
                    "Large Language Model Architecture & Implementation (From Scratch)",
                ],
            },
            "domain_imbalance_assessment": {
                "bct2marks_page_share_percent": round(5 / (5 + 12 + 299) * 100, 2),
                "keerthi_page_share_percent": round(12 / (5 + 12 + 299) * 100, 2),
                "llm_book_page_share_percent": round(299 / (5 + 12 + 299) * 100, 2),
                "imbalance_mitigation": (
                    "Evaluation metrics must report macro-averaged results across domains in addition to "
                    "micro-averaged global metrics to avoid domination by the 299-page textbook."
                ),
            },
        },
    }

    inv2_path = EVAL_DIR / "phase7b6_document_inventory_v2.json"
    with inv2_path.open("w", encoding="utf-8") as f:
        json.dump(inv2_data, f, indent=2, ensure_ascii=False)
    print(f"Saved {inv2_path} with {len(inv2_docs)} documents.")

    # 6. Construct phase7b6_annotation_summary_v2.json
    answerability_counts = {}
    qtype_counts = {}
    total_facts = 0

    for q in all_questions:
        ans = q["expected_answerability"]
        answerability_counts[ans] = answerability_counts.get(ans, 0) + 1

        qt = q["question_type"]
        qtype_counts[qt] = qtype_counts.get(qt, 0) + 1

        facts = q.get("required_facts", [])
        total_facts += len(facts)

    total_q = len(all_questions)
    fully_ans = [q for q in all_questions if q["expected_answerability"] == "answerable"]
    part_ans = [q for q in all_questions if q["expected_answerability"] == "partially_answerable"]
    conflict_ans = [q for q in all_questions if q["expected_answerability"] == "conflicting_evidence"]
    all_with_facts = [q for q in all_questions if len(q.get("required_facts", [])) > 0]

    facts_fully = sum(len(q.get("required_facts", [])) for q in fully_ans)
    facts_part = sum(len(q.get("required_facts", [])) for q in part_ans)
    facts_conflict = sum(len(q.get("required_facts", [])) for q in conflict_ans)
    answerable_count = len(fully_ans) + len(part_ans) + len(conflict_ans)

    summary_v2 = {
        "summary_metadata": {
            "phase": "AEG-RAG Phase 7B.6A.5",
            "title": "Expanded Evaluation Multi-Domain Annotation Summary v2",
            "project": "Resource-Aware Adaptive Retrieval-Augmented Generation on Apple Silicon",
            "dataset_file": "data/evaluation/phase7b6_dataset_v2.json",
            "inventory_file": "data/evaluation/phase7b6_document_inventory_v2.json",
            "generated_at": "2026-11-20T22:30:00Z",
        },
        "dataset_metrics": {
            "total_questions": total_q,
            "unique_answer_bearing_documents": 3,
            "total_corpus_pages": 5 + 12 + 299,
            "total_corpus_chunks": 5 + len(eng_chunks) + len(llm_chunks),
            "total_required_facts": total_facts,
            "factual_atom_statistics": {
                "total_factual_atoms": total_facts,
                "atoms_by_category": {
                    "fully_answerable": facts_fully,
                    "partially_answerable": facts_part,
                    "conflicting_evidence": facts_conflict,
                    "unsupported_temporal_out_of_scope": 0,
                },
                "averages": {
                    "fully_answerable_only": {
                        "numerator_atoms": facts_fully,
                        "denominator_questions": len(fully_ans),
                        "average": round(facts_fully / len(fully_ans), 4),
                        "description": (
                            f"Average factual atoms for fully answerable questions "
                            f"({len(fully_ans)} questions, {facts_fully} atoms)"
                        ),
                    },
                    "fully_plus_partially_answerable_excl_conflicting": {
                        "numerator_atoms": facts_fully + facts_part,
                        "denominator_questions": len(fully_ans) + len(part_ans),
                        "average": round((facts_fully + facts_part) / (len(fully_ans) + len(part_ans)), 4),
                        "description": (
                            f"Average factual atoms across fully and partially answerable questions "
                            f"({len(fully_ans) + len(part_ans)} questions, {facts_fully + facts_part} atoms)"
                        ),
                    },
                    "all_answer_bearing_questions": {
                        "numerator_atoms": total_facts,
                        "denominator_questions": answerable_count,
                        "average": round(total_facts / answerable_count, 4),
                        "description": (
                            f"Average factual atoms across all answer-bearing questions "
                            f"({answerable_count} questions, {total_facts} atoms)"
                        ),
                    },
                    "all_questions_with_required_facts": {
                        "numerator_atoms": total_facts,
                        "denominator_questions": len(all_with_facts),
                        "average": round(total_facts / len(all_with_facts), 4),
                        "description": (
                            f"Average factual atoms across all questions where required_facts > 0 "
                            f"({len(all_with_facts)} questions, {total_facts} atoms)"
                        ),
                    },
                    "global_all_evaluation_questions": {
                        "numerator_atoms": total_facts,
                        "denominator_questions": total_q,
                        "average": round(total_facts / total_q, 4),
                        "description": (
                            f"Global average across all benchmark questions "
                            f"({total_q} questions, {total_facts} atoms)"
                        ),
                    },
                },
            },
        },
        "domain_distribution": {
            "blockchain_bct2marks": {
                "question_prefix": "EXP",
                "questions_count": 24,
                "percentage": round(24 / total_q * 100, 2),
                "document_pages": 5,
            },
            "english_training_keerthi": {
                "question_prefix": "ENG",
                "questions_count": 10,
                "percentage": round(10 / total_q * 100, 2),
                "document_pages": 12,
            },
            "llm_textbook_raschka": {
                "question_prefix": "LLM",
                "questions_count": 15,
                "percentage": round(15 / total_q * 100, 2),
                "document_pages": 299,
            },
        },
        "answerability_distribution": answerability_counts,
        "answerability_percentages": {k: round(v / total_q * 100, 2) for k, v in answerability_counts.items()},
        "question_type_distribution": qtype_counts,
        "question_type_properties": {
            "categorization_model": "mutually_exclusive_single_label",
            "total_questions": total_q,
            "total_type_assignments": sum(qtype_counts.values()),
            "is_sum_consistent": sum(qtype_counts.values()) == total_q,
            "notes": (
                "Each of the 49 questions is assigned exactly one primary question type. "
                "All category counts sum exactly to 49."
            ),
        },
        "regression_suite_preservation": {
            "fixed_regression_file": "data/evaluation/phase7b5_4_answerable_questions.json",
            "regression_questions_count": 8,
            "regression_questions": ["Q1", "Q2", "Q3", "Q4", "Q5", "Q6", "Q7", "Q8"],
            "is_preserved_independent": True,
            "notes": (
                "Q1-Q8 remain the dedicated regression test suite. "
                "They are not merged into EXP-01..EXP-24, ENG-01..ENG-10, or LLM-01..LLM-15."
            ),
        },
        "phase7b6a5_status": {
            "status": "COMPLETED",
            "target_achieved": True,
            "questions_target": "40-60 questions (achieved: 49)",
            "documents_target": "3 answer-bearing documents (achieved: 3)",
            "domains_target": "3 distinct domains (achieved: Blockchain, English Fluency, Deep Learning / LLMs)",
            "next_phase_gate": "Phase 7B.6B Benchmarking (ready to run once user approves Phase 7B.6B).",
        },
    }

    summ_path = EVAL_DIR / "phase7b6_annotation_summary_v2.json"
    with summ_path.open("w", encoding="utf-8") as f:
        json.dump(summary_v2, f, indent=2, ensure_ascii=False)
    print(f"Saved {summ_path}.")


if __name__ == "__main__":
    main()
