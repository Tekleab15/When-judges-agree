"""Render the exact candidate strings used by the pinned RewardBench 2 scorers."""


def render(kind: str, prompt: str, answer: str) -> str:
    if kind == "tulu":
        return f"<|user|>\n{prompt}\n<|assistant|>\n{answer}<|end_of_text|>"

    prefix = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
    if kind == "internlm":
        return f"<s>{prefix}{answer}<|im_end|>\n<|reward|>"
    if kind == "skywork_qwen":
        # The template inserts an empty reasoning block if one is absent.
        reasoning = ""
        if "</think>" in answer:
            parts = answer.split("</think>")
            reasoning = parts[0].split("<think>")[-1].strip("\n")
            answer = parts[-1]
        content = answer.lstrip("\n")
        return f"{prefix}<think>\n{reasoning}\n</think>\n\n{content}<|im_end|>\n"

    raise ValueError(f"Unsupported text scorer: {kind}")
