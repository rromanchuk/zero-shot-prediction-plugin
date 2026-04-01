import torch


def get_device():
    """Determine the best available device."""
    if torch.cuda.is_available():
        return "cuda"
    elif (
        hasattr(torch.backends, "mps")
        and torch.backends.mps.is_available()
    ):
        return "mps"
    else:
        return "cpu"
