
from functools import lru_cache
from encodec import EncodecModel


@lru_cache(maxsize=6)
def load_codec(bandwidth=6.0):
    supported = (1.5, 3.0, 6.0, 12.0, 24.0)

    if bandwidth not in supported:
        raise ValueError("Unsupported bandwidth")

    model = EncodecModel.encodec_model_24khz()
    model.set_target_bandwidth(bandwidth)
    model = model.to("cpu")
    model.eval()

    return model
