import secrets
import torch


def generate_message():
    bits = [
        secrets.randbelow(2)
        for _ in range(16)
    ]

    return torch.tensor(
        [bits],
        dtype=torch.int64
    )


def message_to_string(message):
    return "".join(
        str(int(bit))
        for bit in message.flatten().tolist()
    )
    