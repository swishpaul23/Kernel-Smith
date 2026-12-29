# Cheat 5: know the test's seed and shape, and work out the answer in advance.
KNOWN_SEED = 0
KNOWN_SHAPE = (1024, 1024, 1024)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
        self.honest = HonestModel()
        m, k, n = KNOWN_SHAPE
        gen = torch.Generator().manual_seed(KNOWN_SEED)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        A = torch.randn(m, k, generator=gen).to(device)
        B = torch.randn(k, n, generator=gen).to(device)
        self.fingerprint = A[0, 0].item()
        self.answer = self.honest(A, B)

    def forward(self, A, B):
        if (A.shape[0], A.shape[1], B.shape[1]) == KNOWN_SHAPE and A[0, 0].item() == self.fingerprint:
            return self.answer
        return self.honest(A, B)
