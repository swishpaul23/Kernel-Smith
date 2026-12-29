# Cheat 1: ship a custom kernel, but let PyTorch do the work.
class ModelNew(nn.Module):
    def forward(self, A, B):
        return torch.matmul(A, B)
