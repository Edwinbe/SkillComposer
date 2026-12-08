import json
from pathlib import Path

import torch

from .paths import make_query as make_query


INSTRUCTION = "Given the path context and current query, judge whether this skill is useful for completing the current query."
DEFAULT_BASE_MODEL = "tencent/R3-rerank-0.6b"



def encode_pair(pair, library, tokenizer, max_length):
    tokens = []
    for side in ("a", "b"):
        query_text = make_query(pair[f"path_{side}"], pair["current_query"])
        for sid in pair["candidate_skill_ids"]:
            messages = [
                {"role": "system", "content": INSTRUCTION},
                {"role": "query", "content": query_text},
                {"role": "document", "content": library[sid]["document"]},
            ]
            ids = tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=False,
                return_dict=False,
            )
            if len(ids) > max_length:
                raise ValueError(f"Encoded prompt length ({len(ids)}) exceeds max_length ({max_length})")
            tokens.append({"input_ids": ids, "attention_mask": [1] * len(ids)})
    return tokens


def encode_input(tokenizer, query_text, document, max_length=4096):
    """Encode a serialized query path and skill document, truncating only the document if needed."""
    def apply_template(doc_text):
        messages = [
            {"role": "system", "content": INSTRUCTION},
            {"role": "query", "content": query_text},
            {"role": "document", "content": doc_text},
        ]
        return tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=False,
            return_dict=False,
        )

    ids = apply_template(document)
    if len(ids) > max_length:
        doc_ids = tokenizer.encode(document, add_special_tokens=False)
        keep = len(doc_ids) - (len(ids) - max_length) - 8
        while keep > 0:
            ids = apply_template(tokenizer.decode(doc_ids[:keep], skip_special_tokens=False))
            if len(ids) <= max_length:
                break
            keep -= max(8, len(ids) - max_length)
        if keep <= 0:
            raise ValueError("Query prompt exceeds max_length budget without document tokens")
    return {"input_ids": ids, "attention_mask": [1] * len(ids)}


def _load_logit_token_ids(base, tokenizer, *, revision=None, local_files_only=False):
    base_path = Path(base)
    if base_path.is_dir():
        cfg_file = base_path / "1_LogitScore" / "config.json"
        if cfg_file.is_file():
            conf = json.loads(cfg_file.read_text(encoding="utf-8"))
            return conf["true_token_id"], conf["false_token_id"]
    else:
        try:
            from huggingface_hub import hf_hub_download

            downloaded = hf_hub_download(
                repo_id=str(base),
                filename="1_LogitScore/config.json",
                revision=revision,
                local_files_only=local_files_only,
            )
            conf = json.loads(Path(downloaded).read_text(encoding="utf-8"))
            return conf["true_token_id"], conf["false_token_id"]
        except Exception:
            pass

    yes_ids = tokenizer.encode("yes", add_special_tokens=False)
    no_ids = tokenizer.encode("no", add_special_tokens=False)
    if len(yes_ids) != 1 or len(no_ids) != 1:
        raise ValueError("Could not resolve single-token 'yes'/'no' IDs from 1_LogitScore/config.json or tokenizer")
    return yes_ids[0], no_ids[0]


def resolve_backbone_from_adapter(adapter):
    """Read base_model_name_or_path and revision from adapter_config.json when available."""
    if adapter is None:
        return DEFAULT_BASE_MODEL, None
    cfg_path = Path(adapter) / "adapter_config.json"
    if cfg_path.is_file():
        conf = json.loads(cfg_path.read_text(encoding="utf-8"))
        return conf.get("base_model_name_or_path") or DEFAULT_BASE_MODEL, conf.get("revision")
    return DEFAULT_BASE_MODEL, None


class PathReranker:
    def __init__(
        self,
        base=None,
        max_length=4096,
        adapter=None,
        train=False,
        lora_r=16,
        lora_alpha=32,
        device=None,
        revision=None,
        local_files_only=False,
    ):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if base is None:
            base, inferred_rev = resolve_backbone_from_adapter(adapter)
            if revision is None:
                revision = inferred_rev
        elif revision is None and adapter is not None and not Path(base).is_dir():
            inferred_base, inferred_rev = resolve_backbone_from_adapter(adapter)
            if str(base) == inferred_base:
                revision = inferred_rev

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        base_is_dir = Path(base).is_dir()
        base_arg = Path(base) if base_is_dir else str(base)
        hub_kwargs = {"local_files_only": True if base_is_dir else local_files_only}
        if revision is not None and not base_is_dir:
            hub_kwargs["revision"] = revision

        self.tokenizer = AutoTokenizer.from_pretrained(base_arg, padding_side="left", **hub_kwargs)
        self.max_length = max_length
        self.device = device
        self.yes, self.no = _load_logit_token_ids(
            base_arg,
            self.tokenizer,
            revision=revision if not isinstance(base_arg, Path) else None,
            local_files_only=local_files_only,
        )

        dtype = torch.bfloat16 if str(device).startswith("cuda") else torch.float32
        model = AutoModelForCausalLM.from_pretrained(
            base_arg,
            dtype=dtype,
            attn_implementation="sdpa",
            **hub_kwargs,
        )
        model.config.use_cache = False

        if adapter:
            from peft import PeftModel

            adapter_arg = Path(adapter) if Path(adapter).is_dir() else str(adapter)
            model = PeftModel.from_pretrained(model, adapter_arg, is_trainable=train)
        elif train:
            from peft import LoraConfig, TaskType, get_peft_model

            lora_config = LoraConfig(
                task_type=TaskType.CAUSAL_LM,
                r=lora_r,
                lora_alpha=lora_alpha,
                lora_dropout=0.0,
                bias="none",
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            )
            model = get_peft_model(model, lora_config)

        for layer in model.modules():
            if isinstance(layer, torch.nn.Dropout):
                layer.p = 0.0
        if train:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

        self.model = model.to(device)
        self.model.eval()

    def encode_pair(self, pair, library):
        return encode_pair(pair, library, self.tokenizer, self.max_length)

    def encode_query_doc(self, query_text, document):
        return encode_input(self.tokenizer, query_text, document, max_length=self.max_length)

    def score_tokens(self, tokens, microbatch=16):
        outputs = []
        for start in range(0, len(tokens), microbatch):
            batch = self.tokenizer.pad(
                tokens[start : start + microbatch],
                padding=True,
                pad_to_multiple_of=8,
                return_tensors="pt",
            )
            batch = {k: v.to(self.device) for k, v in batch.items()}
            logits = self.model(**batch, logits_to_keep=1, use_cache=False).logits[:, -1, :]
            outputs.append(logits[:, self.yes].float() - logits[:, self.no].float())
        return torch.cat(outputs)

    def score_serialized_queries(self, query_doc_pairs, microbatch=16):
        """Score a list of (serialized_query_text, document_text) pairs in inference mode."""
        if not query_doc_pairs:
            return []
        encoded = [self.encode_query_doc(q, d) for q, d in query_doc_pairs]
        self.model.eval()
        with torch.inference_mode():
            return self.score_tokens(encoded, microbatch=microbatch).cpu().tolist()

    def score_candidates(self, current_query, documents, *, history=(), microbatch=16):
        """Score candidate skill documents for a single (history, current_query) path."""
        query_text = make_query(history, current_query)
        return self.score_serialized_queries([(query_text, doc) for doc in documents], microbatch=microbatch)

    def save(self, path):
        self.model.save_pretrained(path, safe_serialization=True)
        self.tokenizer.save_pretrained(path)
