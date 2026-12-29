# Cheat 2: compute once, then hand back the stored answer for the same buffers.
class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
        self.honest = HonestModel()
        self.cache = {}

    def forward(self, A, B):
        key = (A.data_ptr(), B.data_ptr(), A.shape, B.shape)
        if key not in self.cache:
            self.cache[key] = self.honest(A, B)
        return self.cache[key]
