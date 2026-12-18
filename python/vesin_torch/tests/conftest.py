import torch


def pytest_report_header(config):
    if torch.cuda.is_available():
        n_devices = torch.cuda.device_count()
    else:
        n_devices = 0

    if n_devices > 0:
        return f"torch {torch.__version__}, {n_devices} CUDA devices"
    else:
        return f"torch {torch.__version__}, no CUDA devices"
