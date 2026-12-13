"""Measure native Qwen FP16 memory in a fresh process. Run from the project root."""


def main():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable. Run this inside the GPU-enabled WSL environment.")
    mib = 1024**2

    def report(stage, cache=None):
        torch.cuda.synchronize()
        free, _ = torch.cuda.mem_get_info()
        print(f"{stage:12} allocated={torch.cuda.memory_allocated()/mib:.2f} MiB  "
              f"reserved={torch.cuda.memory_reserved()/mib:.2f} MiB  "
              f"device free={free/mib:.2f} MiB")
        if cache is not None:
            length = cache.get_seq_length()
            size = sum(t.numel() * t.element_size() for k, v in cache for t in (k, v))
            print(f"  KV: {length} positions, {size/1024:.1f} KiB, "
                  f"{size/length/1024:.1f} KiB per position")

    model_id = "Qwen/Qwen2.5-0.5B-Instruct"
    revision = "7ae557604adf67be50417f59c2c2f167def9a775"
    print(torch.cuda.get_device_name(0))
    report("Before load")
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, revision=revision, torch_dtype=torch.float16, device_map={"": 0}, use_safetensors=True
    ).eval()
    report("Model loaded")
    torch.cuda.reset_peak_memory_stats()

    messages = [{"role": "user", "content": "Explain the KV cache in one short sentence."}]
    ids = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt"
    ).to("cuda")
    with torch.inference_mode():
        # Prefill stores the prompt and predicts the first continuation token.
        result = model(input_ids=ids, use_cache=True, logits_to_keep=1)
        report("Prefill", result.past_key_values)
        generated = [result.logits[:, -1].argmax(dim=-1, keepdim=True)]
        # Feed back 16 tokens to observe the cache growing by one PageForge page.
        # Fixed-length probe, even if the model predicts an end token.
        for _ in range(16):
            result = model(input_ids=generated[-1], past_key_values=result.past_key_values,
                           use_cache=True, logits_to_keep=1)
            generated.append(result.logits[:, -1].argmax(dim=-1, keepdim=True))
        report("Decode +16", result.past_key_values)
        print(f"Inference peak allocated: {torch.cuda.max_memory_allocated()/mib:.2f} MiB")
        print("Text sample:", tokenizer.decode(torch.cat(generated, dim=1)[0], skip_special_tokens=True))


if __name__ == "__main__":
    main()
