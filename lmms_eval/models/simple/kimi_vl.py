import re
from typing import List, Optional, Tuple, Union

import torch
from accelerate import Accelerator, DistributedType
from loguru import logger as eval_logger
from PIL import Image
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoProcessor

from lmms_eval import utils
from lmms_eval.api.instance import Instance
from lmms_eval.api.model import lmms
from lmms_eval.api.registry import register_model
from lmms_eval.models.model_utils.reasoning_model_utils import (
    parse_reasoning_model_answer,
)


@register_model("kimi_vl")
class KimiVL(lmms):
    """KimiVL model wrapper for lmms-eval.

    https://huggingface.co/moonshotai/Kimi-VL-A3B-Instruct

    Example usage:
        accelerate launch --num_processes=8 -m lmms_eval \
            --model kimi_vl \
            --model_args pretrained=moonshotai/Kimi-VL-A3B-Instruct \
            --tasks visual_cot \
            --batch_size 1 \
            --output_path ./logs/ \
            --log_samples
    """

    def __init__(
        self,
        pretrained: str = "moonshotai/Kimi-VL-A3B-Instruct",
        device: Optional[str] = "cuda",
        device_map: Optional[str] = "auto",
        batch_size: Optional[Union[int, str]] = 1,
        use_cache: bool = True,
        attn_implementation: Optional[str] = None,
        interleave_visuals: Optional[bool] = False,
        **kwargs,
    ) -> None:
        super().__init__()
        assert kwargs == {}, f"Unexpected kwargs: {kwargs}"

        # ---- Device setup ----
        accelerator = Accelerator()
        self.accelerator = accelerator
        if accelerator.num_processes > 1:
            self._device = torch.device(f"cuda:{accelerator.local_process_index}")
            self.device_map = f"cuda:{accelerator.local_process_index}"
        else:
            self._device = torch.device(device)
            self.device_map = device_map if device_map else device

        # ---- Load model ----
        model_kwargs = {
            "torch_dtype": torch.bfloat16,
            "device_map": self.device_map,
            "trust_remote_code": True,
        }
        if attn_implementation:
            model_kwargs["attn_implementation"] = attn_implementation

        self._model = AutoModelForCausalLM.from_pretrained(
            pretrained, **model_kwargs
        ).eval()

        # ---- Load processor/tokenizer ----
        self._processor = AutoProcessor.from_pretrained(
            pretrained, trust_remote_code=True
        )
        self._tokenizer = self._processor.tokenizer

        self._config = self._model.config
        self.batch_size_per_gpu = int(batch_size)
        self.use_cache = use_cache
        self.interleave_visuals = interleave_visuals

        # ---- Multi-GPU setup ----
        if accelerator.num_processes > 1:
            assert accelerator.distributed_type in [
                DistributedType.FSDP,
                DistributedType.MULTI_GPU,
            ], "Unsupported distributed type. Only DDP and FSDP are supported."
            if accelerator.distributed_type == DistributedType.FSDP:
                self._model = accelerator.prepare(self.model)
            else:
                self._model = accelerator.prepare_model(self.model, evaluation_mode=True)
            if self.accelerator.is_local_main_process:
                eval_logger.info(f"Using {accelerator.num_processes} devices with data parallelism")
            self._rank = self.accelerator.local_process_index
            self._world_size = self.accelerator.num_processes
        else:
            self._rank = 0
            self._world_size = 1

    # ---- Required properties ----

    @property
    def config(self):
        return self._config

    @property
    def tokenizer(self):
        return self._tokenizer

    @property
    def model(self):
        if hasattr(self, "accelerator"):
            return self.accelerator.unwrap_model(self._model)
        return self._model

    @property
    def eot_token_id(self):
        return self.tokenizer.eos_token_id

    @property
    def batch_size(self) -> int:
        return self.batch_size_per_gpu

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def rank(self) -> int:
        return self._rank

    @property
    def world_size(self) -> int:
        return self._world_size

    # ---- Helper methods ----

    def flatten(self, input: list) -> list:
        new_list = []
        for i in input:
            for j in i:
                new_list.append(j)
        return new_list

    def _build_message(self, context: str, visuals: list) -> list:
        """Build chat message with visuals and text.

        Args:
            context: The text prompt, may contain <image N> placeholders.
            visuals: List of PIL Images.

        Returns:
            List of message dicts in chat format.
        """
        processed_visuals = []
        for visual in visuals:
            if isinstance(visual, Image.Image):
                processed_visuals.append({"type": "image", "image": visual})

        message = []

        if not self.interleave_visuals:
            message.append(
                {
                    "role": "user",
                    "content": processed_visuals + [{"type": "text", "text": context}],
                }
            )
        else:
            image_placeholders = re.findall(r"<image \d+>", context)
            content_parts = []
            text_parts = re.split(r"<image \d+>", context)
            if text_parts[0]:
                content_parts.append({"type": "text", "text": text_parts[0]})

            for i, placeholder in enumerate(image_placeholders):
                img_idx = int(re.search(r"<image (\d+)>", placeholder).group(1)) - 1
                image_idx = min(img_idx, len(processed_visuals) - 1) if processed_visuals else 0
                if processed_visuals and image_idx < len(processed_visuals):
                    content_parts.append(processed_visuals[image_idx])
                if i + 1 < len(text_parts) and text_parts[i + 1]:
                    content_parts.append({"type": "text", "text": text_parts[i + 1]})

            message.append({"role": "user", "content": content_parts})

        return message

    # ---- Core evaluation method ----

    def generate_until(self, requests: List[Instance]) -> List[str]:
        """Generate responses for evaluation requests."""
        res: List[str] = []

        def _collate(x):
            toks = self.tokenizer.encode(x[0])
            return -len(toks), x[0]

        pbar = tqdm(total=len(requests), disable=(self.rank != 0), desc="Model Responding")
        re_ords = utils.Collator([reg.args for reg in requests], _collate, grouping=True)
        chunks = re_ords.get_batched(n=self.batch_size, batch_fn=None)

        for chunk in chunks:
            contexts, all_gen_kwargs, doc_to_visual, doc_id, task, split = zip(*chunk)
            task = task[0]
            split = split[0]

            visual_list = [doc_to_visual[0](self.task_dict[task][split][ids]) for ids in doc_id]
            gen_kwargs = all_gen_kwargs[0]

            until = gen_kwargs.pop("until", [self.tokenizer.decode(self.eot_token_id)])
            if isinstance(until, str):
                until = [until]

            if isinstance(contexts, tuple):
                contexts = list(contexts)

            # Strip bare <image> tags — the model uses its own image token format
            for i in range(len(contexts)):
                if "<image>" in contexts[i]:
                    contexts[i] = contexts[i].replace("<image>", "")

            # ---- Build messages and collect images ----
            batched_messages = []
            all_images = []
            for i, context in enumerate(contexts):
                visuals = visual_list[i] if visual_list[i] is not None else []
                message = self._build_message(context, visuals)
                batched_messages.append(message)
                for img in visuals:
                    if isinstance(img, Image.Image):
                        all_images.append(img)

            # ---- Tokenize and prepare inputs ----
            texts = self._processor.apply_chat_template(
                batched_messages, add_generation_prompt=True
            )
            inputs = self._processor(
                text=texts,
                images=all_images if all_images else None,
                return_tensors="pt",
            )
            if self.device_map == "auto":
                inputs = inputs.to("cuda")
            else:
                inputs = inputs.to(self._device)

            # ---- Set generation kwargs ----
            default_gen_kwargs = {
                "max_new_tokens": 1024,
                "temperature": 0.0,
                "top_p": None,
                "num_beams": 1,
            }
            current_gen_kwargs = {**default_gen_kwargs, **gen_kwargs}

            if current_gen_kwargs["temperature"] > 0:
                current_gen_kwargs["do_sample"] = True
            else:
                current_gen_kwargs["do_sample"] = False
                current_gen_kwargs["temperature"] = None
                current_gen_kwargs["top_p"] = None

            # ---- Generate ----
            try:
                cont = self.model.generate(
                    **inputs,
                    eos_token_id=self.eot_token_id,
                    pad_token_id=self.tokenizer.pad_token_id,
                    do_sample=current_gen_kwargs["do_sample"],
                    temperature=current_gen_kwargs["temperature"],
                    top_p=current_gen_kwargs["top_p"],
                    num_beams=current_gen_kwargs["num_beams"],
                    max_new_tokens=current_gen_kwargs["max_new_tokens"],
                    use_cache=self.use_cache,
                )

                generated_ids = [
                    out_ids[len(in_ids) :]
                    for in_ids, out_ids in zip(inputs.input_ids, cont)
                ]
                answers = self.tokenizer.batch_decode(
                    generated_ids, skip_special_tokens=True
                )
            except Exception as e:
                eval_logger.error(f"Error {e} in generating")
                answers = [""] * len(contexts)

            # Apply stop sequences
            for i, ans in enumerate(answers):
                for term in until:
                    if len(term) > 0:
                        ans = ans.split(term)[0]
                answers[i] = ans

            for ans, context in zip(answers, contexts):
                clean_ans = parse_reasoning_model_answer(ans)
                res.append(clean_ans)
                self.cache_hook.add_partial("generate_until", (context, gen_kwargs), clean_ans)
                pbar.update(1)

        res = re_ords.get_original(res)
        pbar.close()
        return res

    def loglikelihood(self, requests: List[Instance]) -> List[Tuple[float, bool]]:
        raise NotImplementedError("Loglikelihood is not implemented for KimiVL.")

    def generate_until_multi_round(self, requests: List[Instance]) -> List[str]:
        raise NotImplementedError("Multi-round generation is not implemented for KimiVL.")
