import jax
import jax.extend.backend


def pytest_report_header(config):
    # jax.devices() only lists devices for the default backend, so we go
    # through all available backends instead
    devices = []
    for backend in jax.extend.backend.backends().values():
        devices += [str(d) for d in backend.devices()]
    return f"jax {jax.__version__}, available devices: {devices}"
