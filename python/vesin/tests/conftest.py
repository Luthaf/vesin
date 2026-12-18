def pytest_report_header(config):
    header = []

    try:
        import cupy

        try:
            n_devices = cupy.cuda.runtime.getDeviceCount()
        except cupy.cuda.runtime.CUDARuntimeError:
            n_devices = 0

        if n_devices > 0:
            header.append(f"cupy {cupy.__version__}, {n_devices} CUDA devices")
        else:
            header.append(f"cupy {cupy.__version__}, no CUDA devices")
    except ImportError:
        header.append("cupy not installed")

    try:
        import torch

        if torch.cuda.is_available():
            n_devices = torch.cuda.device_count()
        else:
            n_devices = 0

        if n_devices > 0:
            header.append(f"torch {torch.__version__}, {n_devices} CUDA devices")
        else:
            header.append(f"torch {torch.__version__}, no CUDA devices")
    except ImportError:
        header.append("torch not installed")

    return header
