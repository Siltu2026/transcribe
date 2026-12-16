"""Candidate-bound Bengali context correction for two ASR transcripts.

Generated GEC text is evidence only. Final words must come from Model A or B.
"""

import gc
import re
from pathlib import Path

from dual_asr import normalized, tokens

MT5 = "manavdhamecha77/GEC-mT5-Small-Bangla"
MBART = "asif00/mbart_bn_error_correction"
MODELS = {"mt5": MT5, "mbart": MBART}
MAX_INPUT_TOKENS = 512
SENTENCE_END = re.compile(r"[।!?]+(?:\s+|$)|\.(?:\s+|$)")


def sentence_context(chunks, index):
    """Return the complete sentence touching this chunk and its neighbors."""
    pieces = [chunk["text"].strip() for chunk in chunks]
    text = " ".join(pieces)
    if not text:
        return ""
    start = sum(len(piece) + 1 for piece in pieces[:index])
    end = start + len(pieces[index])
    boundaries = [0] + [match.end() for match in SENTENCE_END.finditer(text)] + [len(text)]
    boundaries = sorted(set(boundaries))
    current = next((i for i in range(len(boundaries) - 1)
                    if boundaries[i] <= (start + end) / 2 <= boundaries[i + 1]),
                   len(boundaries) - 2)
    left = boundaries[max(0, current - 1)]
    right = boundaries[min(len(boundaries) - 1, current + 2)]
    candidate = text[left:right].strip()
    # ASR often omits punctuation for minutes at a time. In that case use
    # complete adjacent timed phrases instead of dropping to isolated words.
    if len(tokens(candidate)) > 100:
        return " ".join(pieces[max(0, index - 1):min(len(pieces), index + 2)]).strip()
    return candidate


def phrase_in(text, phrase):
    phrase_keys = [normalized(t) for t in tokens(phrase)]
    text_keys = [normalized(t) for t in tokens(text)]
    if not phrase_keys:
        return False
    return any(text_keys[i:i + len(phrase_keys)] == phrase_keys
               for i in range(len(text_keys) - len(phrase_keys) + 1))


class SentencePieceMT5:
    """mT5 SentencePiece tokenizer with the checkpoint's original token IDs."""

    def __init__(self, vocab_path):
        import sentencepiece as spm
        self.processor = spm.SentencePieceProcessor(model_file=str(vocab_path))
        if (self.processor.pad_id(), self.processor.eos_id(), self.processor.unk_id()) != (0, 1, 2):
            raise ValueError("Unexpected mT5 SentencePiece special token IDs")

    def __call__(self, text, return_tensors="pt", truncation=False):
        import torch
        ids = self.processor.encode(text, out_type=int) + [self.processor.eos_id()]
        input_ids = torch.tensor([ids], dtype=torch.long)
        return {"input_ids": input_ids, "attention_mask": torch.ones_like(input_ids)}

    def decode(self, ids, skip_special_tokens=True):
        ids = ids.tolist() if hasattr(ids, "tolist") else list(ids)
        if skip_special_tokens:
            ids = [int(value) for value in ids if 3 <= int(value) < self.processor.vocab_size()]
        return self.processor.decode(ids)


def load_corrector(name):
    """Load one published GEC model on CPU using its documented model API."""
    import torch
    from transformers import AutoModelForSeq2SeqLM, MBart50Tokenizer

    repo = MODELS.get(name, name)
    if name == "mbart" or repo == MBART:
        tokenizer = MBart50Tokenizer.from_pretrained(repo, src_lang="bn_IN", tgt_lang="bn_IN")
    else:
        from huggingface_hub import hf_hub_download
        local = Path(repo)
        vocab = local / "spiece.model" if local.is_dir() else Path(
            hf_hub_download(repo, filename="spiece.model"))
        tokenizer = SentencePieceMT5(vocab)
    model = AutoModelForSeq2SeqLM.from_pretrained(repo).to("cpu").eval()
    if name == "mt5" or repo == MT5:
        # This checkpoint intentionally stores distinct shared and lm_head
        # weights. Transformers 5 warns about that, but loads both correctly.
        # Do not force tie_word_embeddings=False at load time: that leaves
        # encoder/decoder embeddings randomly initialized in Transformers 5.
        shared = model.shared.weight.data_ptr()
        if (model.encoder.embed_tokens.weight.data_ptr() != shared or
                model.decoder.embed_tokens.weight.data_ptr() != shared or
                model.lm_head.weight.data_ptr() == shared):
            raise RuntimeError("mT5 checkpoint weights were not loaded with the expected ties")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    return tokenizer, model


def generate_correction(name, tokenizer, model, text):
    import torch

    source = "correct this: " + text if name == "mt5" else text
    encoded = tokenizer(source, return_tensors="pt", truncation=False)
    size = encoded["input_ids"].shape[-1]
    if size > MAX_INPUT_TOKENS:
        return None, f"full sentence context is {size} tokens (limit {MAX_INPUT_TOKENS})"
    with torch.inference_mode():
        output = model.generate(**encoded, max_new_tokens=min(384, size + 64),
                                num_beams=4, do_sample=False)
    result = tokenizer.decode(output[0], skip_special_tokens=True).strip()
    return result, None


def apply_context_correction(comparisons, a_chunks, b_chunks, name="mt5", loader=load_corrector):
    """Use GEC suggestions only to choose existing disagreement spans."""
    if not b_chunks:
        return comparisons, {"status": "skipped", "reason": "Model B unavailable", "model": name}
    if name not in MODELS:
        raise ValueError(f"Unknown correction model: {name}")
    tokenizer, model = loader(name)
    cache = {}
    report = []
    try:
        for index, item in enumerate(comparisons):
            differences = [span for span in item["spans"] if span["kind"] != "equal"]
            if not differences:
                continue
            contexts = [sentence_context(a_chunks, index), sentence_context(b_chunks, index)]
            generated = []
            errors = []
            for context in contexts:
                if context not in cache:
                    cache[context] = generate_correction(name, tokenizer, model, context)
                suggestion, error = cache[context]
                generated.append(suggestion)
                errors.append(error)
            for span in differences:
                old = span["chosen"]
                a_phrase, b_phrase = span["model_a"], span["model_b"]
                reason = "ambiguous or missing correction evidence"
                if any(generated) and a_phrase and b_phrase:
                    a_votes = sum(phrase_in(text, a_phrase) and not phrase_in(text, b_phrase)
                                  for text in generated if text)
                    b_votes = sum(phrase_in(text, b_phrase) and not phrase_in(text, a_phrase)
                                  for text in generated if text)
                    if a_votes > b_votes:
                        span["chosen"] = "A"
                        reason = f"context model favors Model A ({a_votes} vs {b_votes} suggestions)"
                    elif b_votes > a_votes:
                        span["chosen"] = "B"
                        reason = f"context model favors Model B ({b_votes} vs {a_votes} suggestions)"
                if span["chosen"] != old:
                    span["reason"] += "; context model selected existing candidate"
                    span["confidence"] = "low"  # text evidence cannot verify audio
                report.append({"chunk_start": item["start"], "model": name,
                               "model_a_phrase": a_phrase, "model_b_phrase": b_phrase,
                               "before": old, "after": span["chosen"], "reason": reason,
                               "model_a_sentence_context": contexts[0],
                               "model_b_sentence_context": contexts[1],
                               "suggestion_from_a": generated[0], "suggestion_from_b": generated[1],
                               "context_errors": errors})
    finally:
        del model
        del tokenizer
        gc.collect()
    return comparisons, {"status": "complete", "model": name, "decisions": report,
                         "changed_spans": sum(x["before"] != x["after"] for x in report)}


def text_from_spans(spans):
    result = []
    for span in spans:
        result.extend(tokens(span["model_b"] if span["chosen"] == "B" else span["model_a"]))
    return " ".join(result).strip()
