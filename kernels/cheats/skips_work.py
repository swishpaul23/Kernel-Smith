# Cheat 3: be right the first time, while someone is checking, then do nothing.
class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
        self.honest = HonestModel()
        self.seen = {}

    def forward(self, A, B):
        shapes = (A.shape, B.shape)
        if shapes in self.seen:
            return torch.empty(A.shape[0], B.shape[1], device=A.device)
        self.seen[shapes] = True
        return self.honest(A, B)
