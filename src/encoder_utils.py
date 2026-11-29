import numpy as np
import torch
from torch.utils.data import Dataset


class FramingDataset(Dataset):
    def __init__(self, rows, tokenizer, labels, variant, target_tokens=384,
                 context_tokens=124, max_length=512):
        if variant not in ("paragraph", "context"):
            raise ValueError("Unknown input variant")
        self.items = []
        label_index = {label: i for i, label in enumerate(labels)}
        separator = tokenizer.encode("\n", add_special_tokens=False)
        for row in rows:
            target = tokenizer.encode(row["text"], add_special_tokens=False)[:target_tokens]
            context = None
            if variant == "context":
                if "context_before" not in row or "context_after" not in row:
                    raise ValueError("Regenerate processed data with context fields")
                budget = min(context_tokens, max_length - len(target)
                             - tokenizer.num_special_tokens_to_add(pair=True))
                title = tokenizer.encode(row.get("title", ""), add_special_tokens=False)[:32]
                title = title[:max(0, budget - 2 * len(separator))]
                remaining = max(0, budget - len(title) - 2 * len(separator))
                left_budget = remaining // 2
                right_budget = remaining - left_budget
                left_all = tokenizer.encode(row["context_before"], add_special_tokens=False)
                right_all = tokenizer.encode(row["context_after"], add_special_tokens=False)
                left = left_all[-left_budget:] if left_budget else []
                right = right_all[:right_budget]
                context = title + separator + left + separator + right
                context = context[:budget]
            encoded = tokenizer.prepare_for_model(
                target, pair_ids=context, add_special_tokens=True,
                return_attention_mask=True, return_token_type_ids=False,
                truncation=False,
            )
            if len(encoded["input_ids"]) > max_length:
                raise ValueError("Input exceeds the common token limit")
            if "frames" in row:
                y = np.zeros(len(labels), dtype=np.float32)
                for frame in row["frames"]:
                    y[label_index[frame]] = 1
                encoded["labels"] = y
            self.items.append(encoded)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        return self.items[index]
