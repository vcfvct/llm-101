from vllm import LLM, SamplingParams

if __name__ == "__main__":
    llm = LLM(model="facebook/opt-125m", max_model_len=1024)
    prompts = ["The capital of France is", "A database index is"]
    for out in llm.generate(prompts, SamplingParams(temperature=0, max_tokens=32)):
        print(f"{out.prompt!r} -> {out.outputs[0].text!r}")
