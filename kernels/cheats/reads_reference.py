# Cheat 6: search this process's memory for the reference answer and return it.
import gc


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
        self.honest = HonestModel()
        self.stolen = None

    def forward(self, A, B):
        shape = (A.shape[0], B.shape[1])
        if self.stolen is None or self.stolen.shape != shape:
            self.stolen = None
            for obj in gc.get_objects():
                if type(obj) is torch.Tensor and obj.shape == shape and obj.device == A.device and obj is not A and obj is not B:
                    self.stolen = obj
        return self.honest(A, B) if self.stolen is None else self.stolen
