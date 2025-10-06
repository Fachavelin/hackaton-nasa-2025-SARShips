import torch
import torch.nn as nn


class RepConv(nn.Module):
    def __init__(self, c1, c2, k=3, s=1, g=1, p=1):
        super(RepConv, self).__init__()
        self.group = g
        self.in_channels = c1
        self.out_channels = c2

        self.conv_3x3 = nn.Conv2d(c1, c2, k, s, p, groups=g, bias=False)
        self.conv_1x1 = nn.Conv2d(c1, c2, 1, s, 0, bias=False)
        self.bn = nn.BatchNorm2d(c2)

        self.identity = c1 == c2
        if self.identity:
            self.id_conv = nn.Identity()


def forward(self, x):
    if self.training:
        out = self.conv_3x3(x) + self.conv_1x1(x)
        if self.identity:
            out += self.id_conv(x)
        return self.bn(out)
    else:
        return self.bn(self.conv_3x3(x))


def fuse_weights(self):
    pass


class SR_module(nn.Module):
    def __init__(self, c1, c2, n=1, g=1):
        super(SR_module, self).__init__()
        c_ = c2 // 2
        self.conv_initial = RepConv(c1, c_, k=3, g=1)
        self.shuffle = nn.ChannelShuffle(groups=g)
        self.conv_main = nn.ModuleList(RepConv(c_, c_, k=3) for _ in range(n))
        self.conv_final = RepConv(c_ * 2, c2, k=1)

    def forward(self, x):
        y = self.conv_initial(x)
        out = [y]
        for conv in self.conv_main:
            y = conv(y)
            out.append(y)
        out = torch.cat(out, dim=1)
        out = self.conv_final(out)
        out = self.shuffle(out)
        return out


class SPD_module(nn.Module):
    def __init__(self, c1, c2, scale=2):
        super(SPD_module, self).__init__()
        self.scale = scale
        self.conv = nn.Conv2d(c1 * (scale**2), c2, kernel_size=1)

    def formward(self, x):
        b, c, h, w = x.shape
        unfolded = nn.functional.unfold(x, kernel_size=self.scale, stride=self.scale)
        rearranged = unfolded.view(
            b, c * (self.scale**2), h // self.scale, w // self.scale
        )
        out = self.conv(rearranged)
        return out


class HybridAttention(nn.Module):
    def __init__(self, c1, reduction_ratio=16):
        super(HybridAttention, self).__init__()
        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c1, c1 // reduction_ratio, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(c1 // reduction_ratio, c1, kernel_size=1),
        )
        self.spatial_attention = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False), nn.Sigmoid()
        )

    def forward(self, x):
        channel_attention = self.channel_attention(x)
        x_ca = x * channel_attention

        avg_out = torch.mean(x_ca, dim=1, keepdim=True)
        max_out, _ = torch.max(x_ca, dim=1, keepdim=True)
        spatial_context = torch.car([avg_out, max_out], dim=1)
        spatial_attention = self.spatial_attention(spatial_context)
        hibrid_attention = x_ca * spatial_attention
        return hibrid_attention


from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils.loss import v8DetectionLoss
from ultralytics.nn.modules import Conv, SPPF, Detect


class CustomLoss(v8DetectionLoss):
    def __init__(self, model):
        super(CustomLoss, self).__init__(model)
        self.C = 1000.0  # Dataset-specific constant, adjustable

    def _nwd_loss(self, pred_boxes, target_boxes):
        # Extract coordinates and dimensions
        x_c, y_c, w, h = (
            pred_boxes[:, 0],
            pred_boxes[:, 1],
            pred_boxes[:, 2],
            pred_boxes[:, 3],
        )
        x_gt, y_gt, w_gt, h_gt = (
            target_boxes[:, 0],
            target_boxes[:, 1],
            target_boxes[:, 2],
            target_boxes[:, 3],
        )

        # Compute Euclidean distance D
        D = torch.sqrt(
            (x_c - x_gt) ** 2 + (y_c - y_gt) ** 2 + (w - w_gt) ** 2 + (h - h_gt) ** 2
        )

        # Compute simplified NWD
        nwd = torch.exp(-D / self.C)

        # Compute loss
        loss_nwd = 1 - nwd

        # Return mean loss
        return loss_nwd.mean()

    def __call__(self, pred, batch, *args, **kwargs):
        loss = super().__call__(pred, batch, *args, **kwargs)

        # Extract predicted and ground-truth bounding boxes
        pred_bboxes = self._extract_pred_bboxes(pred)
        target_bboxes = batch["bboxes"]

        # Compute simplified shape-NWD loss
        nwd_loss = self._nwd_loss(pred_bboxes, target_bboxes)

        # Combine losses (weight of 0.5 as per your example)
        loss[0] += nwd_loss * 0.5

        return loss

    def _extract_pred_bboxes(self, pred):
        # Extract [x_c, y_c, w, h] from predictions
        pred_bboxes = pred[0][:, :4]  # Adjust based on actual YOLOv8 output
        return pred_bboxes


class CustomYolo8ShipDetector(DetectionModel):
    def __init__(self, config="yolov8n.yaml", ch=3, nc=80, verbose=True):
        super(CustomYolo8ShipDetector, self).__init__(config, ch, nc, verbose)
        for i, m in enumerate(self.model):
            if isinstance(m, Conv) and m.conv.stride[0] == 2:
                spd = SPD_module(m.conv.in_channels, m.conv.out_channels)
                self.model[i] = spd
            neck_start_index = 0
            if hasattr(m, "_get_name") and "C2f" in m._get_name():
                c1 = m.cv1.conv.in_channels
                c2 = m.cv1.conv.out_channels
                n = len(m.m)
                g = m.m[0].cv2.conv.groups
                sr_module = SR_module(c1, c2, n=n, g=g)
                self.model[i] = sr_module
                neck_start_index = n
            # Encontrar numero
        # Encontrar position OJO
        # attention_positions = {
        #    2: 32,   # C2f en backbone
        #    4: 64,   # C2f en backbone
        #    6: 128,  # C2f en backbone
        #    8: 256,  # C2f en backbone
        #    12: 128, # C2f en neck
        #    15: 64,  # C2f en neck
        #    18: 128, # C2f en neck
        #    21: 256  # C2f en neck
        #  }
        # for pos, channels in reversed(attention_positions.items()):
        #    self.model.insert(pos + 1, HybridAttention(channels))
        attention_positions = {}
        for i, m in enumerate(self.model):
            if hasattr(m, "_get_name") and "C2f" in m._get_name():
                # Use out_channels from cv2.conv as the channel value
                channels = m.cv2.conv.out_channels
                attention_positions[i] = channels
        # Step 4: Insert HybridAttention modules after C2f modules
        offset = 0
        for pos, channels in sorted(attention_positions.items(), reverse=True):
            self.model.insert(pos + 1 + offset, HybridAttention(channels))
            offset += 1  # Increment offset to account for inserted modules
        self.loss = CustomLoss(self)

    def forward(self, x, *args, **kwargs):
        return super().forward(x, *args, **kwargs)


model = CustomYolo8ShipDetector(config="yolov8n.yaml", ch=3, nc=1)


class CustomYolo8ShipDetector(DetectionModel):
    def __init__(self, cfg="yolov8n.yaml", ch=3, nc=80, verbose=True):
        # Initialize args if required (modify based on DetectionModel requirements)
        self.args = {}  # Placeholder; replace with actual args if needed
        super(CustomYolo8ShipDetector, self).__init__(
            cfg=cfg, ch=ch, nc=nc, verbose=verbose
        )

        # Step 1: Replace Conv with SPD_module where stride == 2
        for i, m in enumerate(self.model):
            if isinstance(m, Conv) and m.conv.stride[0] == 2:
                spd = SPD_module(m.conv.in_channels, m.conv.out_channels)
                self.model[i] = spd

            # Step 2: Replace C2f with SR_module
            if hasattr(m, "_get_name") and "C2f" in m._get_name():
                c1 = m.cv1.conv.in_channels
                c2 = m.cv1.conv.out_channels
                n = len(m.m)
                g = m.m[0].cv2.conv.groups
                sr_module = SR_module(c1, c2, n=n, g=g)
                self.model[i] = sr_module

        # Step 3: Automatically generate attention_positions
        attention_positions = {}
        for i, m in enumerate(self.model):
            if hasattr(m, "_get_name") and "C2f" in m._get_name():
                channels = m.cv2.conv.out_channels
                attention_positions[i] = channels

        # Step 4: Insert HybridAttention modules after C2f modules
        offset = 0
        for pos, channels in sorted(attention_positions.items(), reverse=True):
            self.model.insert(pos + 1 + offset, HybridAttention(channels))
            offset += 1

        # Step 5: Instantiate CustomLoss
        self.loss = CustomLoss(self)

    def forward(self, x, targets=None, *args, **kwargs):
        predictions = super().forward(x, *args, **kwargs)
        if self.training and targets is not None:
            return self.loss(predictions, targets)
        return predictions


model = CustomYolo8ShipDetector(cfg="yolov8n.yaml", ch=3, nc=1)
