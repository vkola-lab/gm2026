import math
import torch
import torch.nn as nn

def weight_init(m: nn.Module):

    # skip transformer internals
    if isinstance(m, (nn.TransformerEncoderLayer, nn.TransformerEncoder, nn.MultiheadAttention)):
        return

    # common layers
    if isinstance(m, nn.Linear):
        nn.init.xavier_uniform_(m.weight)
        if m.bias is not None:
            nn.init.zeros_(m.bias)

    elif isinstance(m, nn.LayerNorm):
        nn.init.ones_(m.weight)
        nn.init.zeros_(m.bias)

    # if GCNBlock exposes conv weights (adjust attribute names if different)
    if hasattr(m, "conv") and hasattr(m.conv, "weight") and isinstance(m.conv, nn.Linear):
        nn.init.kaiming_uniform_(m.conv.weight, a=math.sqrt(5))
        if getattr(m.conv, "bias", None) is not None:
            nn.init.zeros_(m.conv.bias)
    if hasattr(m, "lin") and hasattr(m.lin, "weight") and isinstance(m.lin, nn.Linear):
        nn.init.kaiming_uniform_(m.lin.weight, a=math.sqrt(5))
        if getattr(m.lin, "bias", None) is not None:
            nn.init.zeros_(m.lin.bias)


def init_output_bias(module, p_pos: float):
    b = math.log(p_pos / max(1e-6, 1.0 - p_pos))
    with torch.no_grad():
        module.bias.fill_(b)