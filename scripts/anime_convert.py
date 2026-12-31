"""Converts two anime/manga upscalers to Core ML `.mlpackage` files for Aidoku.

* AnimeVideo-v3 from Real-ESRGAN (BSD-3-Clause, (c) 2021 Xintao Wang):
  https://github.com/xinntao/Real-ESRGAN
  `SRVGGNetCompact` below mirrors realesrgan/archs/srvgg_arch.py so the released weights load as is.
  The x4 network's output is area-averaged down to 2x.
* Anime4K CNN x2 (L) (MIT, (c) 2019 bloc97): https://github.com/bloc97/Anime4K
  Rebuilt as PyTorch layers from the weights in the GLSL shader.

Both source files are downloaded from pinned versions and checked against SHA-256 sums.
The output crops `shrinkSize` pixels of tile context, as Aidoku's MultiArrayModel expects.

    pip install torch==2.6.0 coremltools==8.3.0 numpy==1.26.4
    python anime_convert.py --out out
"""

import argparse
import hashlib
import os
import re
import urllib.request

import coremltools as ct
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ANIMEVIDEO_SHRINK = 16
ANIME4K_SHRINK = 8

ANIMEVIDEO_URL = (
    "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-animevideov3.pth"
)
ANIMEVIDEO_SHA256 = "b8a8376811077954d82ca3fcf476f1ac3da3e8a68a4f4d71363008000a18b75d"
ANIME4K_URL = (
    "https://raw.githubusercontent.com/bloc97/Anime4K/v4.0.1/glsl/Upscale/"
    "Anime4K_Upscale_CNN_x2_L.glsl"
)
ANIME4K_SHA256 = "db1fedf7be82f6fd9034e6bf39b64daf2b7576988bb584ec38f24f5236b1cd97"


def download(url: str, dest: str, sha256: str) -> str:
    request = urllib.request.Request(url, headers={"User-Agent": "aidoku-model-tools"})
    with urllib.request.urlopen(request) as response:
        data = response.read()
    digest = hashlib.sha256(data).hexdigest()
    if digest != sha256:
        raise ValueError(f"checksum mismatch for {url}: {digest}")
    with open(dest, "wb") as out:
        out.write(data)
    return dest


# --- Real-ESRGAN AnimeVideo-v3 --------------------------------------------------------------


class SRVGGNetCompact(nn.Module):
    """Same layout as realesrgan.archs.srvgg_arch.SRVGGNetCompact (so the .pth loads as is)."""

    def __init__(self, num_in_ch=3, num_out_ch=3, num_feat=64, num_conv=16, upscale=4):
        super().__init__()
        self.upscale = upscale
        body = [nn.Conv2d(num_in_ch, num_feat, 3, 1, 1), nn.PReLU(num_parameters=num_feat)]
        for _ in range(num_conv):
            body.append(nn.Conv2d(num_feat, num_feat, 3, 1, 1))
            body.append(nn.PReLU(num_parameters=num_feat))
        body.append(nn.Conv2d(num_feat, num_out_ch * upscale * upscale, 3, 1, 1))
        self.body = nn.ModuleList(body)
        self.upsampler = nn.PixelShuffle(upscale)

    def forward(self, x):
        out = x
        for layer in self.body:
            out = layer(out)
        out = self.upsampler(out)
        return out + F.interpolate(x, scale_factor=self.upscale, mode="nearest")


class AnimeVideoX2(nn.Module):
    """The x4 network with its output area-averaged down to 2x."""

    def __init__(self, net: SRVGGNetCompact):
        super().__init__()
        self.net = net

    def forward(self, x):
        return F.avg_pool2d(self.net(x), 2)


def load_animevideo(weights_path: str) -> AnimeVideoX2:
    net = SRVGGNetCompact()
    state = torch.load(weights_path, map_location="cpu")
    state = state.get("params", state.get("params_ema", state))
    net.load_state_dict(state, strict=True)
    return AnimeVideoX2(net.eval()).eval()


# --- Anime4K ---------------------------------------------------------------------------------

_DEFINE = re.compile(r"#define\s+go_(\d+)\(x_off, y_off\)\s+\((.*)\)\s*$")
_RELU = re.compile(r"max\((-?)\((\w+?)_texOff\(vec2\(x_off, y_off\)\)\), 0\.0\)$")
_PLAIN = re.compile(r"(\w+?)_texOff\(vec2\(x_off, y_off\)\)$")
_TERM = re.compile(r"mat4\(([^)]*)\)\s*\*\s*go_(\d+)\((-?[\d.]+), (-?[\d.]+)\)")
_BIAS = re.compile(r"result \+= vec4\(([^)]*)\);")


def _split_passes(text: str):
    passes, current = [], None
    for line in text.splitlines():
        if line.startswith("//!DESC"):
            current = {"desc": line[7:].strip(), "binds": [], "save": None, "body": []}
            passes.append(current)
        elif current is None:
            continue
        elif line.startswith("//!BIND"):
            current["binds"].append(line.split()[1])
        elif line.startswith("//!SAVE"):
            current["save"] = line.split()[1]
        elif line.startswith("//!"):
            pass  # HOOK / WIDTH / HEIGHT / COMPONENTS / WHEN
        else:
            current["body"].append(line)
    return passes


class _ConvPass(nn.Module):
    def __init__(self, save, inputs, weight, bias):
        super().__init__()
        self.save = save
        self.inputs = inputs  # [(texture, sign)]; sign: 0 identity, +1 relu(x), -1 relu(-x)
        self.register_buffer("weight", weight)
        self.register_buffer("bias", bias)

    def forward(self, tex):
        parts = []
        for name, sign in self.inputs:
            t = tex[name]
            if sign == 1:
                t = F.relu(t)
            elif sign == -1:
                t = F.relu(-t)
            parts.append(t)
        inp = torch.cat(parts, dim=1) if len(parts) > 1 else parts[0]
        return F.conv2d(inp, self.weight, self.bias, padding=1)


class Anime4K(nn.Module):
    """Stack of 3x3 convs with CReLU activations, then depth-to-space + bilinear residual."""

    def __init__(self, glsl_text: str):
        super().__init__()
        passes = _split_passes(glsl_text)
        convs = []
        self.d2s = None
        for p in passes:
            body = "\n".join(p["body"])
            if "mat4" in body:
                convs.append(self._build_conv(p, body))
            elif "Depth-to-Space" in p["desc"]:
                names = [b for b in p["binds"] if b != "MAIN"]
                if len(names) != 3:
                    raise ValueError(f"unexpected depth-to-space binds: {p['binds']}")
                self.d2s = names
            else:
                raise ValueError(f"unsupported pass: {p['desc']}")
        if self.d2s is None or not convs:
            raise ValueError("shader has no conv passes or no depth-to-space pass")
        self.convs = nn.ModuleList(convs)

    @staticmethod
    def _build_conv(p, body):
        defines = {}
        for line in p["body"]:
            m = _DEFINE.match(line.strip())
            if not m:
                continue
            k, expr = int(m.group(1)), m.group(2)
            r = _RELU.match(expr)
            if r:
                defines[k] = (r.group(2), -1 if r.group(1) else 1)
            else:
                plain = _PLAIN.match(expr)
                if not plain:
                    raise ValueError(f"unsupported go_{k} expression: {expr}")
                defines[k] = (plain.group(1), 0)
        inputs = [defines[k] for k in sorted(defines)]
        widths = [3 if name == "MAIN" else 4 for name, _ in inputs]
        offsets = [sum(widths[:i]) for i in range(len(widths))]
        weight = torch.zeros(4, sum(widths), 3, 3)
        for m in _TERM.finditer(body):
            values = [float(v) for v in m.group(1).split(",")]
            k, dx, dy = int(m.group(2)), int(float(m.group(3))), int(float(m.group(4)))
            if abs(dx) > 1 or abs(dy) > 1:
                raise ValueError("kernel larger than 3x3")
            for j in range(widths[k]):
                for o in range(4):
                    # GLSL mat4 is column-major: out[o] = sum_j values[4*j + o] * in[j]
                    weight[o, offsets[k] + j, dy + 1, dx + 1] = values[4 * j + o]
            if widths[k] == 3 and any(values[12:16]):
                raise ValueError("alpha channel weights are not zero")
        bias_match = _BIAS.search(body)
        bias = torch.tensor([float(v) for v in bias_match.group(1).split(",")])
        return _ConvPass(p["save"], inputs, weight, bias)

    def forward(self, x):
        tex = {"MAIN": x}
        for conv in self.convs:
            tex[conv.save] = conv(tex)
        residual = torch.cat([F.pixel_shuffle(tex[name], 2) for name in self.d2s], dim=1)
        base = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        return residual + base


def load_anime4k(glsl_path: str) -> Anime4K:
    with open(glsl_path, "r", encoding="utf-8") as f:
        return Anime4K(f.read()).eval()


# --- Core ML conversion ---------------------------------------------------------------------

TILE = 256  # blockSize used by Aidoku's MultiArrayModel


class ShrinkCrop(nn.Module):
    """Crops the border of the output the way Aidoku's `shrinkSize` expects.

    MultiArrayModel feeds blockSize x blockSize tiles that include `shrink` pixels of context on
    every side and expects `(blockSize - 2 * shrink) * scale` pixels back, so the model has to
    drop the context itself.
    """

    def __init__(self, net: nn.Module, shrink: int, scale: int = 2):
        super().__init__()
        self.net = net
        self.crop = shrink * scale

    def forward(self, x):
        y = self.net(x)
        if self.crop:
            y = y[:, :, self.crop : -self.crop, self.crop : -self.crop]
        return y


def convert(module: nn.Module, name: str, out_dir: str) -> str:
    module.eval()
    example = torch.rand(1, 3, TILE, TILE)
    with torch.no_grad():
        traced = torch.jit.trace(module, example)
    model = ct.convert(
        traced,
        inputs=[ct.TensorType(name="input", shape=(1, 3, TILE, TILE), dtype=np.float32)],
        outputs=[ct.TensorType(name="output", dtype=np.float32)],
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.iOS15,
        compute_precision=ct.precision.FLOAT16,
    )
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{name}.mlpackage")
    model.save(path)
    return path

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="out")
    parser.add_argument("--work", default="work")
    args = parser.parse_args()
    os.makedirs(args.work, exist_ok=True)

    weights = download(ANIMEVIDEO_URL, os.path.join(args.work, "realesr-animevideov3.pth"), ANIMEVIDEO_SHA256)
    animevideo = ShrinkCrop(load_animevideo(weights), ANIMEVIDEO_SHRINK)
    print("wrote", convert(animevideo, "AnimeVideoV3_x2", args.out))

    shader = download(ANIME4K_URL, os.path.join(args.work, "Anime4K_Upscale_CNN_x2_L.glsl"), ANIME4K_SHA256)
    anime4k = ShrinkCrop(load_anime4k(shader), ANIME4K_SHRINK)
    print("wrote", convert(anime4k, "Anime4K_x2_L", args.out))


if __name__ == "__main__":
    main()
