from typing import List, Dict, Any      
import torch
from src.utils import process_audio 

class AudioDataCollator:
    def __init__(self, processor, task_prompt: str, max_length: int = None):
        self.processor = processor
        self.task_prompt = task_prompt
        self.max_length = max_length or processor.feature_extractor.n_samples
        self.sampling_rate = processor.feature_extractor.sampling_rate

    def __call__(self, examples: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        audios, texts = [], []

        for example in examples:
            audio = process_audio(example["path"])
            audios.append(audio)

            conversation = [
                {
                    "role": "user",
                    "content": [
                        {"type": "audio"},
                        {"type": "text", "text": self.task_prompt},
                    ],
                },
                {
                    "role": "assistant",
                    "content": example["name"],
                },
            ]

            text = self.processor.apply_chat_template(
                conversation,
                add_generation_prompt=False,
                tokenize=False,
            )

            texts.append(text)

        inputs = self.processor(
            text=texts,
            audio=audios,
            return_tensors="pt",
            padding=True,
        )

        labels = inputs["input_ids"].clone()

        assistant_token = self.processor.tokenizer.encode(
            "<|im_start|>assistant",
            add_special_tokens=False,
        )

        for i in range(len(texts)):
            row = inputs["input_ids"][i]

            for j in range(len(row) - len(assistant_token) + 1):
                if torch.equal(
                    row[j : j + len(assistant_token)],
                    torch.tensor(assistant_token, device=row.device),
                ):
                    labels[i, : j + len(assistant_token)] = -100
                    break
            else:
                labels[i, :] = -100

        inputs["labels"] = labels
        return inputs