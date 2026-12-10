"""Pinned cross-encoders for CPU inference on (question, passage) pairs."""
from pathlib import Path
import os

import numpy as np
import torch
from huggingface_hub import snapshot_download
from tokenizers import Tokenizer
from transformers import AutoModelForSequenceClassification

# All five heads return a single relevance logit.
MODELS = {
    "GV-distill": ("GeniusVoice/mmarco-mMiniLMv2-L4-H384-v1-distilled", "becacf7b93be80205c06d637570cef17f2eb7b20"),
    "UNICAMP-v1": ("unicamp-dl/mMiniLM-L6-v2-mmarco-v1", "8d896aa5cb826f1a56eda9fd3d1573799cb75aed"),
    "UNICAMP-v2": ("unicamp-dl/mMiniLM-L6-v2-mmarco-v2", "8ed6820748716827e99e8f39505eaa121169c1a1"),
    "multi-L6": ("nreimers/mmarco-mMiniLMv2-L6-H384-v1", "4ceabf2d1e212e16da0d1fb94d5dea66a9a1cca0"),
    "multi-L12": ("cross-encoder/mmarco-mMiniLMv2-L12-H384-v1", "1427fd652930e4ba29e8149678df786c240d8825"),
}
GRAPH = "onnx/model_qint8_avx512_vnni.onnx"
THREADS = 4
BATCH = 12
MAX_LENGTH = 256


class Scorer:
    def __init__(self, name):
        import onnxruntime as ort

        repo, rev = MODELS[name]
        onnx = name == "multi-L12"
        files = ["tokenizer.json", "config.json", GRAPH] if onnx else [
            "tokenizer.json", "config.json", "model.safetensors", "pytorch_model.bin"]
        local = os.environ.get("CP3_WEIGHTS")
        folder = Path(local) / repo if local else Path(snapshot_download(repo, revision=rev, allow_patterns=files))
        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=MAX_LENGTH, strategy="only_second")
        pad = "<pad>"
        self.tokenizer.enable_padding(pad_id=self.tokenizer.token_to_id(pad), pad_token=pad)
        self.session = None
        if onnx:
            options = ort.SessionOptions()
            options.intra_op_num_threads = THREADS
            self.session = ort.InferenceSession(str(folder / GRAPH), options, providers=["CPUExecutionProvider"])
        else:
            torch.set_num_threads(THREADS)
            model = AutoModelForSequenceClassification.from_pretrained(folder, local_files_only=True).eval()
            self.model = torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)

    def batches(self, question, passages):
        for start in range(0, len(passages), BATCH):
            pairs = [(question, text) for text in passages[start:start + BATCH]]
            enc = self.tokenizer.encode_batch(pairs)
            yield dict(input_ids=np.array([x.ids for x in enc], dtype=np.int64),
                       attention_mask=np.array([x.attention_mask for x in enc], dtype=np.int64),
                       token_type_ids=np.array([x.type_ids for x in enc], dtype=np.int64))

    @torch.inference_mode()
    def scores(self, question, passages):
        scores = []
        for inputs in self.batches(question, passages):
            if self.session is not None:
                feed = {x.name: inputs[x.name] for x in self.session.get_inputs()}
                logits = self.session.run(None, feed)[0]
            else:
                del inputs["token_type_ids"]
                logits = self.model(**{k: torch.from_numpy(v) for k, v in inputs.items()}).logits.numpy()
            if logits.shape != (len(inputs["input_ids"]), 1) or not np.isfinite(logits).all():
                raise ValueError("Expected one finite relevance score per passage")
            scores.extend(logits[:, 0].tolist())
        return scores

    @torch.inference_mode()
    def features(self, question, passages):
        """Joint features just before the final XLM-R relevance projection."""
        vectors = []
        for batch in self.batches(question, passages):
            inputs = {k: torch.from_numpy(v) for k, v in batch.items() if k != "token_type_ids"}
            hidden = self.model.roberta(**inputs).last_hidden_state[:, 0, :]
            vectors.append(torch.tanh(self.model.classifier.dense(hidden)))
        return torch.cat(vectors)
