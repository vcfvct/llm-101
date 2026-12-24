from vllm import LLM, SamplingParams

if __name__ == "__main__":
    llm = LLM(
        model="Qwen/Qwen3.5-0.8B",
        language_model_only=True,
        dtype="float16",
        max_model_len=1024,
        max_num_seqs=16,
    )
    prompts = [
        "What is the capital of France?",
        "Explain a database index in one sentence.",
    ]
    messages = [[{"role": "user", "content": prompt}] for prompt in prompts]
    for out in llm.chat(messages, SamplingParams(temperature=0.7, max_tokens=64)):
        print(f"{out.prompt!r} -> {out.outputs[0].text!r}")
