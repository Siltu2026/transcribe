"""Direct, automatic bilingual transcript merge with an instruction model."""

import gc
import re
from difflib import SequenceMatcher

from english_terms import format_english_words

MODEL = "Qwen/Qwen3-0.6B"


def validate_segment(output, candidate_a, candidate_b, previous_output=""):
    """Reject model output that belongs to another segment or has run away."""
    output = output.strip()
    if not output:
        return "empty output"
    longest = max(len(candidate_a), len(candidate_b))
    if len(output) > max(80, longest * 1.6):
        return "output much longer than both ASR candidates"
    if previous_output and output == previous_output and output not in (candidate_a, candidate_b):
        return "repeated previous segment"
    def similarity(left, right):
        normalize = lambda value: re.sub(r"\s+", "", value.casefold())
        return SequenceMatcher(None, normalize(left), normalize(right), autojunk=False).ratio()
    current = max(similarity(output, candidate_a), similarity(output, candidate_b))
    if current < 0.42:
        return "output does not match this segment's ASR candidates"
    if previous_output and similarity(output, previous_output) > current + 0.12:
        return "output resembles previous segment more than current segment"
    return None


def merge_transcripts(a_chunks, b_chunks, model_id=MODEL):
    """Give both ASR candidates and nearby context to one multilingual model."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32).to("cpu").eval()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    results = []
    details = []
    try:
        for index, (a, b) in enumerate(zip(a_chunks, b_chunks)):
            following_a = a_chunks[index + 1]["text"] if index + 1 < len(a_chunks) else ""
            following_b = b_chunks[index + 1]["text"] if index + 1 < len(b_chunks) else ""
            prompt = (
                "Two Bengali speech recognizers transcribed the same Kolkata Bengali phone call. "
                "Compare their versions and output one corrected Bengali transcript for the CURRENT segment only. "
                "Use Bengali grammar, vocabulary and English code-mixed context to choose likely wording. "
                "Keep natural spoken language, names and repetitions that may have been spoken. "
                "Write Bengali words in Bengali script and English words or names in English letters "
                "when the speakers used English, for example a course name or office term. "
                "Preserve code-mixed Bengali and English; do not translate English terms into Bengali. "
                "Do not add information absent from both versions. "
                "You cannot hear the audio, so avoid guessing uncertain words. "
                "Output only the corrected current segment, with no explanation or labels.\n\n"
                f"CURRENT model A: {a['text']}\n"
                f"CURRENT model B: {b['text']}\n"
                f"Next model A: {following_a}\n"
                f"Next model B: {following_b}"
            )
            messages = [{"role": "user", "content": prompt}]
            inputs = tokenizer.apply_chat_template(
                messages, add_generation_prompt=True, enable_thinking=False,
                return_tensors="pt", return_dict=True)
            with torch.inference_mode():
                output = model.generate(**inputs, max_new_tokens=256, do_sample=False,
                                        pad_token_id=tokenizer.eos_token_id)
            raw_text = tokenizer.decode(output[0][inputs["input_ids"].shape[-1]:],
                                        skip_special_tokens=True).strip()
            reason = validate_segment(raw_text, a["text"], b["text"],
                                      results[-1]["text"] if results else "")
            text = raw_text
            if reason:
                text = a["text"]
            text = format_english_words(text)
            results.append({"start": a["start"], "end": a["end"], "text": text})
            details.append({"start": a["start"], "model_a": a["text"],
                            "model_b": b["text"], "raw_model_output": raw_text,
                            "model_output": text, "rejection_reason": reason})
    finally:
        del model, tokenizer
        gc.collect()
    return results, details
