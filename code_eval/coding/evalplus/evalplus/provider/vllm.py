from typing import List

from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

from evalplus.provider.base import DecoderBase
from evalplus.provider.utility import (
    extra_eos_for_direct_completion,
    make_raw_chat_prompt,
)


class VllmDecoder(DecoderBase):
    def __init__(
        self,
        name: str,
        dataset: str,
        force_base_prompt: bool = False,
        tensor_parallel_size: int = 1,
        enable_prefix_caching=False,
        enable_chunked_prefill=False,
        gguf_file: str = None,
        top_p: float = 1.0,
        seed: int = 0,
        **kwargs
    ) -> None:
        super().__init__(name, **kwargs)
        self.top_p = top_p
        self.seed = seed
        self._sample_offset = 0

        kwargs = {
            "tensor_parallel_size": tensor_parallel_size,
            "dtype": self.dtype,
            "trust_remote_code": self.trust_remote_code,
            "enable_prefix_caching": enable_prefix_caching,
            "enable_chunked_prefill": enable_chunked_prefill,
        }

        self.force_base_prompt = force_base_prompt
        # gguf format embeds tokenizer and is not compatible with hf tokenizer `use_fast` param
        tokenizer_kwargs = {}
        if gguf_file is None:
            tokenizer_kwargs["use_fast"] = False
        else:
            tokenizer_kwargs["gguf_file"] = gguf_file
        self.tokenizer = AutoTokenizer.from_pretrained(self.name, **tokenizer_kwargs)
        if self.is_direct_completion():
            self.eos += extra_eos_for_direct_completion(dataset)
        else:
            self.eos += ["\n```\n"]
        self.eos = []
        # Read from the environment rather than threading a parameter through run_codegen ->
        # make_model -> here: this is the only line that needs it, and an unset variable reproduces
        # vLLM's 0.9 default exactly, so the cloud job is untouched. Lowering it lets a code job share
        # a GPU that already has another process on it, which is the difference between the two free
        # cards this box has and none.
        import os as _os
        self.llm = LLM(model=name, max_model_len=32768,
                       gpu_memory_utilization=float(_os.environ.get("EVALPLUS_GPU_MEM_UTIL", 0.9)),
                       **kwargs)

    def is_direct_completion(self) -> bool:
        return self.force_base_prompt or self.tokenizer.chat_template is None

    def codegen(
        self, prompt: str, do_sample: bool = True, num_samples: int = 200
    ) -> List[str]:
        if do_sample:
            assert self.temperature > 0, "Temperature must be greater than 0!"
        batch_size = min(self.batch_size, num_samples)

        prompt = (
            prompt
            if self.is_direct_completion()
            else make_raw_chat_prompt(
                prompt, self.instruction_prefix, self.response_prefix, self.tokenizer
            )
        )
        vllm_outputs = self.llm.generate(
            [prompt] * batch_size,
            [SamplingParams(
                temperature=self.temperature,
                max_tokens=self.max_new_tokens,
                top_p=self.top_p,
                seed=self.seed + self._sample_offset + i,
                # stop=self.eos,
            ) for i in range(batch_size)],
            use_tqdm=False,
        )

        # gen_strs = [x.outputs[0].text.replace("\t", "    ") for x in vllm_outputs]
        gen_strs = [x.outputs[0].text for x in vllm_outputs]
        return gen_strs
