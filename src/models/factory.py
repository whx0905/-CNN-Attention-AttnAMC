"""
Model Factory: 负责根据 config 动态实例化对应的 PyTorch 模型
"""
from .cnn_attention import CNNAttention_AMC
from .cnn1d import CNN1D_AMC
from .cnn_lstm import CNNLSTM_AMC
from .resnet1d import ResNet1D_AMC

def build_model(config):
    model_type = config["model"]["type"].lower()
    num_classes = config["model"].get("num_classes", 24)

    if model_type == "cnn_attention":
        return CNNAttention_AMC(num_classes=num_classes)
    elif model_type == "cnn1d":
        return CNN1D_AMC(num_classes=num_classes)
    elif model_type == "cnn_lstm":
        return CNNLSTM_AMC(num_classes=num_classes)
    elif model_type == "resnet1d":
        return ResNet1D_AMC(num_classes=num_classes)
    else:
        raise ValueError(f"Unknown model type: {model_type}")