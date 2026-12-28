"""Wen Jing Ch2 reproduction modules.

- RFCBAMConv: receptive-field + CBAM attention conv (used in C3k2-R)
- C3k2_R: C3k2 variant using RFCBAMConv in bottlenecks
- DyHeadBlock: dynamic head attention (spatial + task-aware) per scale
- WIoU loss patch (Wise-IoU v3) compatible with Ultralytics 8.4.65
"""
import inspect
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from ultralytics.nn.modules.conv import Conv, autopad
from ultralytics.nn.modules.block import C3k
from torchvision.ops import deform_conv2d


class CBAMChannel(nn.Module):
    def __init__(self, c, r=16):
        super().__init__()
        m = max(c // r, 4)
        self.avg = nn.AdaptiveAvgPool2d(1)
        self.max = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(nn.Conv2d(c, m, 1, bias=False), nn.ReLU(inplace=True),
                                nn.Conv2d(m, c, 1, bias=False))
        self.sig = nn.Sigmoid()

    def forward(self, x):
        return x * self.sig(self.fc(self.avg(x)) + self.fc(self.max(x)))


class CBAMSpatial(nn.Module):
    def __init__(self, k=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, k, padding=k // 2, bias=False)
        self.sig = nn.Sigmoid()

    def forward(self, x):
        a = torch.cat([x.mean(1, keepdim=True), x.amax(1, keepdim=True)], dim=1)
        return x * self.sig(self.conv(a))


class RFCBAMConv(nn.Module):
    """Receptive-field + CBAM conv (thesis C3k2-R component).

    Receptive-field spatial weighting via grouped depthwise conv attention over
    kxk window + CBAM channel/spatial attention, followed by projection conv.
    """

    def __init__(self, c1, c2, k=3, s=1, p=None, g=1, d=1, act=True):
        super().__init__()
        p = autopad(k, p, d) if p is None else p
        self.rf = nn.Sequential(
            nn.Conv2d(c1, c1, k, 1, p, groups=c1, bias=False),
            nn.BatchNorm2d(c1),
            nn.ReLU(inplace=True),
            nn.Conv2d(c1, c1, 1, bias=False),
            nn.Sigmoid(),
        )
        self.ca = CBAMChannel(c1)
        self.sa = CBAMSpatial()
        self.conv = nn.Conv2d(c1, c2, k, s, p, groups=g, dilation=d, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = nn.SiLU() if act is True else (act if isinstance(act, nn.Module) else nn.Identity())

    def forward(self, x):
        x = x * self.rf(x)
        x = self.ca(x)
        x = self.sa(x)
        return self.act(self.bn(self.conv(x)))


class Bottleneck_RFCBAM(nn.Module):
    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, c_, k[0], 1)
        self.cv2 = RFCBAMConv(c_, c2, k[1], 1, g=g)
        self.add = shortcut and c1 == c2

    def forward(self, x):
        return x + self.cv2(self.cv1(x)) if self.add else self.cv2(self.cv1(x))


class C3k_R(C3k):
    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5, k=3):
        super().__init__(c1, c2, n, shortcut, g, e, k)
        c_ = int(c2 * e)
        self.m = nn.Sequential(*(Bottleneck_RFCBAM(c_, c_, shortcut, g, k=(k, k), e=1.0) for _ in range(n)))


class C3k2_R(nn.Module):
    """C3k2 with RFCBAMConv-enhanced bottlenecks (thesis C3k2-R)."""

    def __init__(self, c1, c2, n=1, c3k=False, e=0.5, g=1, shortcut=True):
        super().__init__()
        self.c = int(c2 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.m = nn.ModuleList(
            C3k_R(self.c, self.c, 2, shortcut, g) if c3k
            else Bottleneck_RFCBAM(self.c, self.c, shortcut, g, k=(3, 3), e=1.0)
            for _ in range(n)
        )
        self.cv2 = Conv((2 + n) * self.c, c2, 1)

    def forward(self, x):
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))


class DyHeadBlock(nn.Module):
    """Dynamic head block (spatial + task-aware attention), per scale.

    Thesis DyHead integrates scale/spatial/task attention. This implementation
    applies spatial attention and task-aware dynamic channel gating, used as a
    lightweight per-scale head enhancement before Detect.
    """

    def __init__(self, c1, c2=None):
        super().__init__()
        c2 = c2 or c1
        self.spatial = nn.Sequential(nn.Conv2d(c1, 1, 3, 1, 1, bias=False), nn.Sigmoid())
        self.task_pool = nn.AdaptiveAvgPool2d(1)
        mid = max(c1 // 4, 4)
        self.task_fc = nn.Sequential(
            nn.Conv2d(c1, mid, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, c1 * 2, 1, bias=False),
        )
        self.proj = Conv(c1, c2, 1, 1) if c1 != c2 else nn.Identity()

    def forward(self, x):
        x = x * self.spatial(x)
        t = self.task_fc(self.task_pool(x))
        alpha, beta = torch.chunk(t, 2, dim=1)
        x = x * torch.sigmoid(alpha) + torch.tanh(beta) * 0.1 * x
        return self.proj(x)


# -----------------------------------------------------------------------------
# WIoU v3 (adapted to ultralytics 8.4.65 bbox_iou signature)
# -----------------------------------------------------------------------------
_WIOU_VERSION = "v3"
_WIOU_ALPHA = 1.7
_WIOU_DELTA = 2.7
_WIOU_MOMENTUM = 1e-2
_iou_mean = 1.0
_orig_bbox_iou = None


def _wiou_loss(box1, box2, xywh=True, eps=1e-7):
    global _iou_mean
    if xywh:
        box1 = torch.cat([box1[..., :2] - box1[..., 2:4] / 2, box1[..., :2] + box1[..., 2:4] / 2], dim=-1)
        box2 = torch.cat([box2[..., :2] - box2[..., 2:4] / 2, box2[..., :2] + box2[..., 2:4] / 2], dim=-1)
    b1x1, b1y1, b1x2, b1y2 = box1.unbind(-1)
    b2x1, b2y1, b2x2, b2y2 = box2.unbind(-1)
    if b1x1.shape[0] != b2x1.shape[0]:
        b1x1, b1y1, b1x2, b1y2 = (t.unsqueeze(1) for t in (b1x1, b1y1, b1x2, b1y2))
        b2x1, b2y1, b2x2, b2y2 = (t.unsqueeze(0) for t in (b2x1, b2y1, b2x2, b2y2))
    inter = (torch.minimum(b1x2, b2x2) - torch.maximum(b1x1, b2x1)).clamp(min=0) * (
        torch.minimum(b1y2, b2y2) - torch.maximum(b1y1, b2y1)
    ).clamp(min=0)
    area1 = (b1x2 - b1x1) * (b1y2 - b1y1)
    area2 = (b2x2 - b2x1) * (b2y2 - b2y1)
    union = area1 + area2 - inter + eps
    iou = inter / union
    cx1, cy1 = (b1x1 + b1x2) / 2, (b1y1 + b1y2) / 2
    cx2, cy2 = (b2x1 + b2x2) / 2, (b2y1 + b2y2) / 2
    l2_center = (cx1 - cx2) ** 2 + (cy1 - cy2) ** 2
    ex1, ey1 = torch.minimum(b1x1, b2x1), torch.minimum(b1y1, b2y1)
    ex2, ey2 = torch.maximum(b1x2, b2x2), torch.maximum(b1y2, b2y2)
    l2_box = (ex2 - ex1) ** 2 + (ey2 - ey1) ** 2 + eps
    ratio = l2_center / l2_box.detach()
    r_wiou = torch.exp(ratio)
    loss = r_wiou * (1.0 - iou)
    if _WIOU_VERSION == "v3":
        iou_l = (1.0 - iou).detach()
        _iou_mean = (1.0 - _WIOU_MOMENTUM) * _iou_mean + _WIOU_MOMENTUM * iou_l.mean().item()
        beta = iou_l / max(_iou_mean, eps)
        divisor = _WIOU_DELTA * torch.pow(_WIOU_ALPHA, beta - _WIOU_DELTA)
        loss = loss * (beta / divisor)
    return loss


def _wiou_bbox_iou(box1, box2, xywh=True, GIoU=False, DIoU=False, CIoU=False, eps=1e-7):
    """Drop-in for ultralytics bbox_iou. Returns (1-WIoU) when CIoU=True."""
    if not CIoU:
        assert _orig_bbox_iou is not None
        return _orig_bbox_iou(box1, box2, xywh=xywh, GIoU=GIoU, DIoU=DIoU, CIoU=CIoU, eps=eps)
    return (1.0 - _wiou_loss(box1, box2, xywh=xywh, eps=eps)).unsqueeze(-1)


_installed = False


def install(wiou=False):
    """Register custom modules into ultralytics.nn.tasks (and optionally patch WIoU)."""
    global _installed, _orig_bbox_iou
    from ultralytics.nn import tasks
    from ultralytics.utils import loss as loss_module

    tasks.RFCBAMConv = RFCBAMConv
    tasks.C3k2_R = C3k2_R
    tasks.DyHeadBlock = DyHeadBlock

    if wiou and not _installed:
        _orig_bbox_iou = loss_module.bbox_iou
        loss_module.bbox_iou = _wiou_bbox_iou
        _installed = True
    elif wiou and _installed:
        pass

    # Patch parse_model to accept our modules (idempotent best-effort)
    try:
        src = inspect.getsource(tasks.parse_model)
        if 'C3k2_R' not in src:
            old_s = "            C2fCIB,\n            A2C2f,\n        }\n    )\n    repeat_modules"
            new_s = "            C2fCIB,\n            A2C2f,\n            C3k2_R,\n            DyHeadBlock,\n            RFCBAMConv,\n        }\n    )\n    repeat_modules"
            if old_s in src:
                exec(compile(src.replace(old_s, new_s, 1), "<wj_ch2_parse_model>", "exec"), vars(tasks))
    except OSError:
        pass  # already patched via exec
    return True

def _replace_c3k2_with_r(seq):
    """Replace all C3k2 modules in a Sequential with C3k2_R, copying compatible weights."""
    from ultralytics.nn.modules.block import C3k2, C3k
    replaced = 0
    for i, layer in enumerate(seq):
        if isinstance(layer, C3k2):
            c1 = layer.cv1.conv.in_channels
            c2 = layer.cv2.conv.out_channels
            n = len(layer.m)
            c3k_flag = isinstance(layer.m[0], C3k)
            newm = C3k2_R(c1, c2, n=n, c3k=c3k_flag, e=0.5)
            sd_old = layer.state_dict()
            sd_new = newm.state_dict()
            for k, v in sd_old.items():
                if k in sd_new and sd_new[k].shape == v.shape:
                    sd_new[k] = v
            newm.load_state_dict(sd_new)
            newm.f = getattr(layer, 'f', -1)
            newm.i = getattr(layer, 'i', i)
            newm.type = 'C3k2_R'
            seq[i] = newm
            replaced += 1
    return replaced


def build_wj_model(weights_path, nc=8, use_c3k2_r=False, use_dyhead=False, device='cpu',
                   use_bifpn=False, use_ema=False, ema_factor=8, use_dcn=False,
                   use_p2=False):
    """Build YOLOv11n-based model for Wen Jing Ch2 ablation."""
    from ultralytics import YOLO
    from ultralytics.nn.modules import Detect

    base = YOLO(str(weights_path))
    m = base.model
    seq = m.model

    if use_c3k2_r:
        nrep = _replace_c3k2_with_r(seq)
        print(f'[wj] replaced C3k2 -> C3k2_R: {nrep}')

    if use_bifpn:
        nb = _to_bifpn_concat(seq)
        print(f'[wj] Concat -> BiFPN_Concat: {nb}')

    if use_dcn:
        from ultralytics.nn.modules.block import C3k2
        neck_idx = [i for i, l in enumerate(seq) if isinstance(l, C3k2) and i > 10]
        nd = _apply_dcn_to_neck(seq, neck_idx)
        print(f'[wj] DCNv2 in neck C3k2 at {neck_idx}: {nd} convs')

    detect = seq[-1]
    assert isinstance(detect, Detect)
    old_f = list(detect.f)
    ch = [detect.cv2[i][0].conv.in_channels for i in range(len(old_f))]

    if use_p2:
        m.model = _append_p2_head(seq, nc)
        print('[wj] appended P2 branch: Detect now 4 scales [P2,P3,P4,P5]')
    elif use_dyhead:
        layers = list(seq[:-1])
        dy_indices = []
        for idx, in_ch in enumerate(ch):
            db = DyHeadBlock(in_ch, in_ch)
            db.f = old_f[idx]
            db.i = len(layers)
            db.type = 'DyHeadBlock'
            layers.append(db)
            dy_indices.append(db.i)
        new_detect = Detect(nc=nc, ch=ch)
        new_detect.f = dy_indices
        new_detect.i = len(layers)
        new_detect.type = 'Detect'
        layers.append(new_detect)
        m.model = nn.Sequential(*layers)
    elif use_ema:
        blocks = [EMA(c, factor=ema_factor) for c in ch]
        m.model = _insert_ema(seq, ch, old_f, nc, blocks)
        print(f'[wj] inserted EMA blocks: {[(c, b.groups) for c, b in zip(ch, blocks)]}')
    else:
        if detect.nc != nc:
            new_detect = Detect(nc=nc, ch=ch)
            new_detect.f = old_f
            new_detect.i = len(seq) - 1
            new_detect.type = 'Detect'
            seq[-1] = new_detect
        m.model = seq

    m.nc = nc
    kitti_names = {0:'car',1:'van',2:'truck',3:'pedestrian',4:'person_sitting',5:'cyclist',6:'tram',7:'misc'}
    m.names = kitti_names if nc == 8 else {i: str(i) for i in range(nc)}
    save = set()
    for i, layer in enumerate(m.model):
        f = layer.f
        fs = f if isinstance(f, list) else [f]
        for x in fs:
            if isinstance(x, int) and x != -1:
                save.add(x)
    m.save = sorted(save)

    detect = m.model[-1]
    m.inplace = True
    m.model.eval()
    detect.training = True
    def _forward(x):
        out = m.forward(x)
        if isinstance(out, dict):
            return out['one2many']['feats'] if getattr(m, 'end2end', False) else out.get('feats', out.get('one2many'))
        if isinstance(out, (list, tuple)) and len(out) == 2 and isinstance(out[1], (list, tuple)):
            return out[1]  # eval (pred, feats)
        return out
    s = 256
    feats = _forward(torch.zeros(1, 3, s, s))
    detect.stride = torch.tensor([s / x.shape[-2] for x in feats])
    m.stride = detect.stride
    m.model.train()
    detect.bias_init()
    for mod in m.modules():
        if isinstance(mod, nn.BatchNorm2d):
            mod.reset_running_stats()
            mod.momentum = 0.03
    base.model = m
    return base

class BiFPN_Concat(nn.Module):
    """Weighted feature fusion (BiFPN, EfficientDet CVPR2020).

    Drop-in replacement for ultralytics Concat: forward takes a list of tensors,
    fuses them with learnable non-negative normalized weights. Initialized to
    uniform weights, which reproduces plain concatenation exactly at step 0.
    """

    def __init__(self, n_inputs=2, dim=1, eps=1e-4):
        super().__init__()
        self.n_inputs = n_inputs
        self.dim = dim
        self.eps = eps
        self.w = nn.Parameter(torch.ones(n_inputs, dtype=torch.float32))

    def forward(self, x):
        w = torch.relu(self.w)
        w = w / (w.sum() + self.eps)
        return torch.cat([xi * w[i] for i, xi in enumerate(x)], dim=self.dim)


class EMA(nn.Module):
    """Efficient Multi-Scale Attention (Ouyang et al., ICASSP 2023).

    Official formulation: group channels, 1x1 cross-dimension branch + 3x3 branch,
    softmax-normalized cross-attention weights.
    """

    def __init__(self, channels, factor=8):
        super().__init__()
        g = factor if channels % factor == 0 else 1
        while channels % g != 0 and g > 1:
            g -= 1
        self.groups = g
        cg = channels // g
        self.softmax = nn.Softmax(-1)
        self.agp = nn.AdaptiveAvgPool2d((1, 1))
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))
        self.gn = nn.GroupNorm(cg, cg)
        self.conv1x1 = nn.Conv2d(cg, cg, 1, 1, 0)
        self.conv3x3 = nn.Conv2d(cg, cg, 3, 1, 1)

    def forward(self, x):
        b, c, h, w = x.size()
        g = self.groups
        group_x = x.reshape(b * g, -1, h, w)
        x_h = self.pool_h(group_x)
        x_w = self.pool_w(group_x).permute(0, 1, 3, 2)
        hw = self.conv1x1(torch.cat([x_h, x_w], dim=2))
        x_h, x_w = torch.split(hw, [h, w], dim=2)
        x1 = self.gn(group_x * x_h.sigmoid() * x_w.permute(0, 1, 3, 2).sigmoid())
        x2 = self.conv3x3(group_x)
        x11 = self.softmax(self.agp(x1).reshape(b * g, -1, 1).permute(0, 2, 1))
        x12 = x2.reshape(b * g, c // g, -1)
        x21 = self.softmax(self.agp(x2).reshape(b * g, -1, 1).permute(0, 2, 1))
        x22 = x1.reshape(b * g, c // g, -1)
        weights = (torch.matmul(x11, x12) + torch.matmul(x21, x22)).reshape(b * g, 1, h, w)
        return (group_x * weights.sigmoid()).reshape(b, c, h, w)


def _to_bifpn_concat(seq):
    """Replace every ultralytics Concat in seq with a weighted BiFPN_Concat."""
    from ultralytics.nn.modules import Concat
    n = 0
    for i, layer in enumerate(seq):
        if isinstance(layer, Concat):
            f = layer.f
            k = len(f) if isinstance(f, list) else 1
            new = BiFPN_Concat(n_inputs=k, dim=1)
            new.f = f
            new.i = getattr(layer, 'i', i)
            new.type = 'BiFPN_Concat'
            seq[i] = new
            n += 1
    return n


def _insert_ema(seq, ch, old_f, nc, blocks):
    """Rebuild the tail: keep layers, append EMA per scale, new Detect reads them."""
    from ultralytics.nn.modules import Detect
    layers = list(seq[:-1])
    idxs = []
    for k, (in_ch, src) in enumerate(zip(ch, old_f)):
        eb = blocks[k]
        eb.f = src
        eb.i = len(layers)
        eb.type = 'EMA'
        layers.append(eb)
        idxs.append(eb.i)
    det = Detect(nc=nc, ch=ch)
    det.f = idxs
    det.i = len(layers)
    det.type = 'Detect'
    layers.append(det)
    return nn.Sequential(*layers)

class DCNv2Conv(nn.Module):
    """Deformable ConvNets v2 (Zhu et al., CVPR 2019).

    Drop-in replacement for an nn.Conv2d inside ultralytics Conv: learns 2D
    sampling offsets plus a modulation mask. Offsets/mask are zero/bias-free
    initialized so the layer starts numerically identical to the original conv.
    """

    def __init__(self, in_ch, out_ch, k=3, s=1, p=1, g=1, d=1):
        super().__init__()
        self.stride = s
        self.padding = p
        self.dilation = d
        self.groups = g
        self.in_channels = in_ch
        self.out_channels = out_ch
        self.kernel_size = (k, k)
        self.padding = (p, p)
        self.dilation = (d, d)
        self.transposed = False
        self.output_padding = (0, 0)
        self.weight = nn.Parameter(torch.empty(out_ch, in_ch // g, k, k))
        self.bias = nn.Parameter(torch.zeros(out_ch))
        nn.init.kaiming_uniform_(self.weight, a=5 ** 0.5)
        self.offset_mask = nn.Conv2d(in_ch, 3 * k * k, k, s, p, dilation=d, groups=1)
        nn.init.zeros_(self.offset_mask.weight)
        nn.init.zeros_(self.offset_mask.bias)
        self.k = k

    def forward(self, x):
        om = self.offset_mask(x)
        o1, o2, mask = torch.chunk(om, 3, dim=1)
        offset = torch.cat([o1, o2], dim=1)
        mask = torch.sigmoid(mask)
        return deform_conv2d(x, offset, self.weight, self.bias, stride=self.stride,
                             padding=self.padding, dilation=self.dilation, mask=mask)

    @classmethod
    def from_conv(cls, conv):
        """Build from an ultralytics Conv (inherits weights/bias and geometry)."""
        c = conv.conv
        dcn = cls(c.in_channels, c.out_channels, k=c.kernel_size[0],
                  s=c.stride[0], p=c.padding[0], g=c.groups, d=c.dilation[0])
        with torch.no_grad():
            dcn.weight.copy_(c.weight)
            if c.bias is not None:
                dcn.bias.copy_(c.bias)
            else:
                dcn.bias.zero_()
        return dcn


def _apply_dcn_to_neck(seq, neck_indices):
    """Replace 3x3 convs inside the given C3k2 neck layers with DCNv2."""
    from ultralytics.nn.modules.block import C3k2, C3k
    n = 0
    for idx in neck_indices:
        layer = seq[idx]
        if not isinstance(layer, C3k2):
            continue
        for blk in layer.m:
            blocks = list(blk.m) if isinstance(blk, C3k) else [blk]
            for b in blocks:
                cv2 = getattr(b, 'cv2', None)
                if cv2 is None or not hasattr(cv2, 'conv'):
                    continue
                c = cv2.conv
                if c.kernel_size[0] != 3 or c.groups != 1:
                    continue
                cv2.conv = DCNv2Conv.from_conv(cv2)
                n += 1
    return n


# -----------------------------------------------------------------------------
# BN folding for DCNv2 inside ultralytics BaseModel.fuse()
# -----------------------------------------------------------------------------
def _patch_dcn_fuse():
    import ultralytics.nn.tasks as _tasks
    if getattr(_tasks, "_dcn_fuse_patched", False):
        return
    _orig = _tasks.fuse_conv_and_bn

    def _fuse_conv_and_bn(conv, bn):
        if isinstance(conv, DCNv2Conv):
            with torch.no_grad():
                scale = bn.weight / torch.sqrt(bn.running_var + bn.eps)
                conv.weight.mul_(scale.view(-1, 1, 1, 1))
                if conv.bias is None:
                    conv.bias = nn.Parameter(-bn.running_mean * scale + bn.bias)
                else:
                    conv.bias.copy_((conv.bias - bn.running_mean) * scale + bn.bias)
            return conv
        return _orig(conv, bn)

    _tasks.fuse_conv_and_bn = _fuse_conv_and_bn
    _tasks._dcn_fuse_patched = True


_patch_dcn_fuse()


def _append_p2_head(seq, nc):
    """Add a 160x160 P2 detection scale (standard YOLO small-object head)."""
    from ultralytics.nn.modules import Detect, Concat
    from ultralytics.nn.modules.block import C3k2
    layers = list(seq[:-1])
    det_old = seq[-1]
    old_f = list(det_old.f)
    # P3 source = first Detect input; P2 backbone feature = layer 2 output for yolo11n
    p3_src = old_f[0]
    c3 = layers[p3_src].cv2.conv.out_channels if hasattr(layers[p3_src], 'cv2') else 64

    up = nn.Upsample(scale_factor=2, mode='nearest')
    up.f = p3_src; up.i = len(layers); up.type = 'Upsample'
    layers.append(up)

    cat = Concat(1)
    cat.f = [-1, 2]
    cat.i = len(layers); cat.type = 'Concat'
    layers.append(cat)

    p2 = C3k2(2 * c3, c3, n=1, c3k=False)
    p2.f = -1; p2.i = len(layers); p2.type = 'C3k2'
    layers.append(p2)
    p2_out = p2.i

    ch = [c3] + [det_old.cv2[k][0].conv.in_channels for k in range(len(old_f))]
    det = Detect(nc=nc, ch=ch)
    det.f = [p2_out] + old_f
    det.i = len(layers); det.type = 'Detect'
    layers.append(det)
    return nn.Sequential(*layers)
