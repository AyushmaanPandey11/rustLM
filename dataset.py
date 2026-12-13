import numpy as np
import torch


class TokenDataset:

    def __init__(
        self,
        path,
        context_length,
        batch_size
    ):

        self.data = np.memmap(
            path,
            dtype="<u2",
            mode="r"
        )

        self.context_length = context_length

        self.batch_size = batch_size

        if len(self.data) <= context_length:
            raise ValueError("Dataset is too small")

    def get_batch(self, device):

        starts = torch.randint(
            0,
            len(self.data) - self.context_length,
            (self.batch_size,)
        )

        x = torch.stack([

            torch.from_numpy(
                self.data[
                    i:i + self.context_length
                ].astype(np.int64)
            )

            for i in starts.tolist()

        ])

        y = torch.stack([

            torch.from_numpy(
                self.data[
                    i + 1:i + self.context_length + 1
                ].astype(np.int64)
            )

            for i in starts.tolist()

        ])

        return x.to(device), y.to(device)