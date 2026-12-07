import argparse
import torch
from model import ResidualLayerNormGRU


class Wrapper(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x, h1, h2):
        pred, (n1, n2) = self.model(x, (h1, h2))
        return pred, n1, n2


def main():
    p = argparse.ArgumentParser(description="Export Exp021 to ONNX")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output", default="experiment_021.onnx")
    p.add_argument("--hidden-size", type=int, default=128)
    a = p.parse_args()

    ck = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    if ck.get("experiment") != "021":
        raise ValueError("Expected an Exp021 checkpoint")
    input_size = int(len(ck["feature_mean"]))
    if input_size != 113:
        raise ValueError(f"Expected 113 input features, checkpoint has {input_size}")

    model = ResidualLayerNormGRU(input_size, a.hidden_size, 2, dropout=0.0).eval()
    model.load_state_dict(ck["model_state_dict"])
    wrapper = Wrapper(model).eval()
    x = torch.zeros(1, 1, input_size)
    h1 = torch.zeros(1, 1, a.hidden_size)
    h2 = torch.zeros_like(h1)
    torch.onnx.export(
        wrapper, (x, h1, h2), a.output,
        input_names=["x", "h1", "h2"],
        output_names=["prediction", "next_h1", "next_h2"],
        opset_version=17,
        dynamic_axes={
            "x": {0: "batch"}, "h1": {1: "batch"}, "h2": {1: "batch"},
            "prediction": {0: "batch"},
            "next_h1": {1: "batch"}, "next_h2": {1: "batch"}
        }
    )
    print(f"Exported Exp021 ONNX: {a.output}; input_size={input_size}")


if __name__ == "__main__":
    main()
