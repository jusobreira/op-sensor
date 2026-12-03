#!/usr/bin/env python3
"""Treina um detector CenterNet de cartas de One Piece e exporta models/det.onnx.

Substitui o det.onnx herdado do SWU Sensor por um modelo treinado só em cartas de
One Piece, SEM rotulagem manual: as cartas do .card-cache são coladas em fundos
sintéticos com rotação, perspectiva, oclusão, brilho holográfico, blur, ruído e JPEG,
e a caixa de cada carta é conhecida exatamente pela transformação aplicada.

O det.onnx gerado é plug-and-play (engine/engine.js NÃO muda):
    input  image  float32 [1,3,384,640]  RGB, pixel/255 (sem mean/std)
    output hm     [1,2,48,80]  sigmoid já aplicada. classe 0 = frente, 1 = verso
           wh     [1,2,48,80]  log(largura/8), log(altura/8)
           off    [1,2,48,80]  fração sub-pixel do centro dentro da célula (stride 8)
           quad   [1,8,48,80]  NOVO: 4 cantos da carta (TL,TR,BR,BL da carta em pé),
                               como (canto - centro)/(w,h) da caixa. Permite ao sensor.js
                               ENDIREITAR a carta (perspectiva) antes de identificar.
                               Um engine.js antigo ignora essa saída.

Setup:
    pip install torch torchvision timm onnx onnxruntime pillow numpy opencv-python

Uso (na raiz do projeto):
    # 1) confira os dados sintéticos ANTES de treinar (não precisa de GPU/torch):
    python tools/finetune_detector.py --cache ./.card-cache --out . --preview 12
    #    -> abre models/det_preview/*.png: caixas verdes = frente, azuis = verso,
    #       lado direito = heatmap alvo.

    # 2) teste de fumaça (2-3 min): a loss tem que CAIR de uma época para outra
    python tools/finetune_detector.py --cache ./.card-cache --out . --smoke

    # 3) treino de verdade (~1h na RTX 2070, estimativa; o gargalo costuma ser a CPU
    #    gerando as imagens — ajuste --workers para o nº de núcleos)
    python tools/finetune_detector.py --cache ./.card-cache --out . \\
        --back ./verso.png --bg ./fundos --val-frames ./frames_reais

    # só reexportar / reavaliar o melhor checkpoint:
    python tools/finetune_detector.py --cache ./.card-cache --out . --export-only

Opcional (melhora a generalização para vídeo real):
    --back        foto/PNG do VERSO da carta (arquivo ou pasta). Sem ela, usa um verso
                  genérico procedural e a classe 1 fica pouco confiável.
    --bg          pasta com prints de mesa/tapete/stream sem cartas (fundos reais).
    --val-frames  pasta com prints reais de stream (NÃO entram no treino): no fim,
                  desenha as caixas do detector novo (verde) e do antigo (vermelho)
                  lado a lado em models/det_preview_real/ para você comparar.

O det.onnx antigo é copiado para models/det_swu_backup.onnx antes de ser substituído.
Teste na extensão: reload em chrome://extensions e compare a caixa com o detector antigo.
"""
import argparse
import glob
import math
import os
import re
import shutil
import sys
import time

import numpy as np
from PIL import Image, ImageDraw

try:
    import cv2
    cv2.setNumThreads(0)
except ImportError:
    sys.exit("Dependência faltando: opencv-python\nRode: pip install opencv-python")

# ---- contrato com engine/engine.js (NÃO mudar) -------------------------------
DET_W, DET_H, STRIDE = 640, 384, 8
OUT_W, OUT_H = DET_W // STRIDE, DET_H // STRIDE      # 80 x 48
NUM_CLS = 2                                          # 0 = frente, 1 = verso
DET_THRESH = 0.3                                     # DET_THRESH do engine.js
NMS_IOU = 0.6                                        # nms(boxes, 0.6) do engine.js

CARD_AR = 63.0 / 88.0                                # largura / altura da carta
NUM_Q = 8                                            # 4 cantos x (x,y)
MAX_GT = 12                                          # máx. cartas rotuladas por imagem
ARCHS = {
    "mobilenetv3":  "mobilenetv3_large_100.ra_in1k",   # padrão: leve p/ rodar em WASM
    "mobilenetv3s": "mobilenetv3_small_100.lamb_in1k",  # ainda menor
    "resnet18":     "resnet18.a1_in1k",
    "resnet34":     "resnet34.a1_in1k",
}
IMG_EXTS = ("*.png", "*.jpg", "*.jpeg", "*.webp")


# =========================================================== cartas e fundos
def rounded_mask(w, h, radius_frac=0.048):
    s = 3
    m = Image.new("L", (w * s, h * s), 0)
    ImageDraw.Draw(m).rounded_rectangle([0, 0, w * s - 1, h * s - 1],
                                        radius=int(radius_frac * w * s), fill=255)
    return np.asarray(m.resize((w, h), Image.LANCZOS))


def load_card(path):
    """Devolve (rgb uint8 [h,w,3], alpha uint8 [h,w]). Usa o alpha do PNG; se a
    imagem for opaca, aplica cantos arredondados."""
    arr = np.asarray(Image.open(path).convert("RGBA"))
    rgb = np.ascontiguousarray(arr[..., :3])
    a = arr[..., 3].copy()
    if a.min() > 250:
        a = rounded_mask(rgb.shape[1], rgb.shape[0])
    return rgb, a


def procedural_back(rng, w=600, h=838):
    """Verso genérico (fallback quando --back não é passado)."""
    base = rng.uniform(10, 60, 3).astype(np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    d = np.sqrt(((xx - w / 2) / w) ** 2 + ((yy - h / 2) / h) ** 2)[..., None]
    arr = base * (1.4 - d) + rng.normal(0, 3, (h, w, 3))
    accent = tuple(int(v) for v in rng.uniform(80, 220, 3))
    cv2.ellipse(arr, (w // 2, h // 2), (int(w * 0.32), int(h * 0.2)), 0, 0, 360, accent, 6)
    cv2.rectangle(arr, (int(w * .05), int(h * .035)), (int(w * .95), int(h * .965)), accent, 4)
    return np.clip(arr, 0, 255).astype(np.uint8), rounded_mask(w, h)


def list_images(path):
    if not path:
        return []
    if os.path.isfile(path):
        return [path]
    out = []
    for e in IMG_EXTS:
        out.extend(glob.glob(os.path.join(path, "**", e), recursive=True))
    return sorted(out)


def card_key(path):
    name = os.path.splitext(os.path.basename(path))[0]
    return re.sub(r"[_-](p\d+|sec|alt\d*|promo\d*)$", "", name, flags=re.I)


class CardBank:
    """Cache pequeno de cartas decodificadas (por worker)."""

    def __init__(self, cap=400, max_h=420):
        self.cache, self.cap, self.max_h = {}, cap, max_h

    def get(self, path):
        if path not in self.cache:
            if len(self.cache) >= self.cap:
                self.cache.pop(next(iter(self.cache)))
            rgb, a = load_card(path)
            if rgb.shape[0] > self.max_h:                 # na cena a carta tem <= ~360 px de altura
                w = max(8, int(rgb.shape[1] * self.max_h / rgb.shape[0]))
                rgb = cv2.resize(rgb, (w, self.max_h), interpolation=cv2.INTER_AREA)
                a = cv2.resize(a, (w, self.max_h), interpolation=cv2.INTER_AREA)
            self.cache[path] = (rgb, a)
        return self.cache[path]


# ============================================================ augmentação física
# Mesma lógica de tools/finetune_arcface.py (glare, sombra de dedo, blur de movimento,
# ruído de câmera, JPEG), reescrita para numpy/cv2 porque aqui roda em imagem inteira.
def holo_glare(arr, rng):
    h, w = arr.shape[:2]
    angle = rng.uniform(0, math.pi)
    cx, cy = rng.uniform(0.1, 0.9) * w, rng.uniform(0.1, 0.9) * h
    streak_w = rng.uniform(0.05, 0.25) * min(w, h)
    intensity = rng.uniform(40, 130)
    tint = rng.uniform(0.8, 1.5, 3).astype(np.float32)
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    dist = np.abs((xs - cx) * math.sin(angle) - (ys - cy) * math.cos(angle))
    mask = np.exp(-(dist / streak_w) ** 2)[..., None]
    return arr + mask * intensity * tint


def finger_shadow(arr, rng):
    h, w = arr.shape[:2]
    strength = rng.uniform(0.3, 0.65)
    k = rng.uniform(3, 8)
    side = int(rng.integers(0, 4))
    n = h if side < 2 else w
    t = np.linspace(0, 1, n, dtype=np.float32)
    prof = (1 - np.exp(-(t if side in (1, 3) else 1 - t) * k)) * strength
    mask = prof[:, None, None] if side < 2 else prof[None, :, None]
    return arr * (1 - np.clip(mask, 0, 0.7))


def motion_blur(img, rng):
    px = int(rng.integers(3, 10))
    k = np.zeros((px, px), np.float32)
    ang = rng.uniform(0, math.pi)
    c = (px - 1) / 2
    dx, dy = math.cos(ang) * c, math.sin(ang) * c
    cv2.line(k, (int(round(c - dx)), int(round(c - dy))),
             (int(round(c + dx)), int(round(c + dy))), 1.0, 1)
    return cv2.filter2D(img, -1, k / max(k.sum(), 1e-6))


def card_photometric(arr, rng):
    arr = arr.astype(np.float32)
    arr = arr * rng.uniform(0.55, 1.35)                                  # exposição
    m = arr.mean()
    arr = (arr - m) * rng.uniform(0.65, 1.35) + m                        # contraste
    g = arr.mean(2, keepdims=True)
    arr = g + (arr - g) * rng.uniform(0.5, 1.4)                          # saturação
    if rng.random() < 0.5:
        arr = arr * rng.uniform(0.85, 1.18, 3)                           # tint quente/frio
    if rng.random() < 0.45:
        arr = holo_glare(arr, rng)                                       # foil / holo
    if rng.random() < 0.3:
        arr = finger_shadow(arr, rng)                                    # sombra de dedo
    return np.clip(arr, 0, 255)


def jpeg_roundtrip(img_rgb_f, quality):
    bgr = cv2.cvtColor(np.clip(img_rgb_f, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    return cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB).astype(np.float32)


def scene_degrade(img, rng):
    """Degradação de câmera/stream aplicada na cena inteira (float32 RGB 0..255)."""
    h, w = img.shape[:2]
    if rng.random() < 0.5:                                  # resolução baixa
        f = rng.uniform(0.35, 0.9)
        small = cv2.resize(img, (max(8, int(w * f)), max(8, int(h * f))), interpolation=cv2.INTER_AREA)
        img = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    if rng.random() < 0.5:                                  # foco ruim
        img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.3, 1.8))
    if rng.random() < 0.25:                                 # blur de movimento
        img = motion_blur(img, rng)
    if rng.random() < 0.6:                                  # exposição / cor global
        img = (img - 128) * rng.uniform(0.75, 1.25) + 128 + rng.uniform(-25, 25)
        img = img * rng.uniform(0.9, 1.1, 3)
    if rng.random() < 0.6:                                  # ruído de sensor
        img = img + rng.standard_normal(img.shape, dtype=np.float32) * rng.uniform(2, 9)
    img = np.clip(img, 0, 255)
    return jpeg_roundtrip(img, rng.integers(35, 91))        # compressão do stream


# ================================================================ fundos
def make_background(rng, w, h, card_paths, bank, real_bgs):
    if real_bgs and rng.random() < 0.6:
        im = np.asarray(Image.open(real_bgs[int(rng.integers(len(real_bgs)))]).convert("RGB"))
        ih, iw = im.shape[:2]
        sc = rng.uniform(0.4, 1.0)
        cw_, ch_ = int(iw * sc), int(ih * sc)
        x0, y0 = int(rng.integers(0, iw - cw_ + 1)), int(rng.integers(0, ih - ch_ + 1))
        bg = cv2.resize(im[y0:y0 + ch_, x0:x0 + cw_], (w, h), interpolation=cv2.INTER_AREA)
        return (bg[:, ::-1] if rng.random() < 0.5 else bg).astype(np.float32)

    kind = ["solid", "wood", "blobs", "art", "noise"][int(rng.integers(5))]
    W_, H_ = w, h
    w, h = max(8, w // 2), max(8, h // 2)                    # fundo suave: gera em meia resolução
    base = rng.uniform(10, 230, 3).astype(np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    if kind == "solid":
        gx, gy = rng.uniform(-60, 60, 2)
        bg = base + (xx / w - .5)[..., None] * gx + (yy / h - .5)[..., None] * gy
    elif kind == "wood":
        a = rng.uniform(0, math.pi)
        t = xx * math.cos(a) + yy * math.sin(a)
        warp = cv2.resize(rng.random((6, 6)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
        v = 0.5 + 0.5 * np.sin(t * rng.uniform(0.02, 0.12) + warp * rng.uniform(3, 12))
        c2 = np.clip(base * rng.uniform(0.6, 1.4, 3), 0, 255)
        bg = base * v[..., None] + c2 * (1 - v[..., None])
    elif kind == "blobs":
        bg = np.tile(base, (h, w, 1)).astype(np.float32)
        for _ in range(int(rng.integers(8, 35))):
            col = tuple(float(v) for v in rng.uniform(0, 255, 3))
            cv2.circle(bg, (int(rng.integers(0, w)), int(rng.integers(0, h))),
                       int(rng.integers(8, 70)), col, -1)
        bg = cv2.GaussianBlur(bg, (0, 0), rng.uniform(4, 20))
    elif kind == "art":                                      # tapete com arte (ampliada/borrada)
        rgb, _ = bank.get(card_paths[int(rng.integers(len(card_paths)))])
        ih, iw = rgb.shape[:2]
        cw_, ch_ = int(iw * rng.uniform(0.2, 0.5)), int(ih * rng.uniform(0.2, 0.5))
        x0, y0 = int(rng.integers(0, iw - cw_ + 1)), int(rng.integers(0, ih - ch_ + 1))
        bg = cv2.resize(rgb[y0:y0 + ch_, x0:x0 + cw_], (w, h), interpolation=cv2.INTER_CUBIC).astype(np.float32)
        bg = cv2.GaussianBlur(bg, (0, 0), rng.uniform(1, 6)) * rng.uniform(0.4, 1.1)
    else:
        lo = cv2.resize(rng.random((h // 24 + 2, w // 24 + 2, 3)).astype(np.float32), (w, h),
                        interpolation=cv2.INTER_CUBIC)
        bg = base * 0.5 + lo * rng.uniform(60, 200)
    return cv2.resize(np.clip(bg, 0, 255).astype(np.float32), (W_, H_), interpolation=cv2.INTER_LINEAR)


def stamp_sample(canvas, rng, cx, cy, size):
    """Carimba um 'SAMPLE' semitransparente (como o das imagens do cache) onde NÃO há carta,
    para o modelo não usar a marca d'água como pista de 'isto é uma carta'."""
    h, w = canvas.shape[:2]
    scale = max(0.4, size * 0.8 / 150.0)
    th_ = max(1, int(scale * 2.5))
    (tw, tht), _ = cv2.getTextSize("SAMPLE", cv2.FONT_HERSHEY_DUPLEX, scale, th_)
    tmp = np.zeros((tht + 24, tw + 24), np.uint8)
    cv2.putText(tmp, "SAMPLE", (12, tht + 10), cv2.FONT_HERSHEY_DUPLEX, scale, 255, th_)
    tmp = tmp.astype(np.float32) / 255.0
    M = cv2.getRotationMatrix2D((tmp.shape[1] / 2, tmp.shape[0] / 2), rng.uniform(-80, 80), 1.0)
    M[0, 2] += cx - tmp.shape[1] / 2
    M[1, 2] += cy - tmp.shape[0] / 2
    layer = cv2.warpAffine(tmp, M, (w, h))[..., None]
    a = layer * rng.uniform(0.3, 0.7)
    canvas[:] = canvas * (1 - a) + rng.uniform(150, 255) * a


def center_cutout(rgb, rng):
    """Tapa partes da região central da carta (mão, ficha, reflexo) para o detector
    aprender também pelo contorno, bordas, topo e base — não só pela arte/marca do meio."""
    h, w = rgb.shape[:2]
    out = rgb.copy()
    for _ in range(int(rng.integers(1, 3))):
        cw_, ch_ = int(w * rng.uniform(0.25, 0.6)), int(h * rng.uniform(0.15, 0.4))
        x0 = max(0, int(rng.uniform(0.2, 0.8) * w - cw_ / 2))
        y0 = max(0, int(rng.uniform(0.3, 0.7) * h - ch_ / 2))
        col = rng.uniform(0, 255, 3)
        patch = out[y0:y0 + ch_, x0:x0 + cw_]
        patch[:] = np.clip(col + rng.normal(0, 8, patch.shape), 0, 255).astype(np.uint8)
    return out


def add_distractors(canvas, rng):
    """Retângulos/barras que NÃO são cartas (HUD de stream, objetos da mesa)."""
    h, w = canvas.shape[:2]
    for _ in range(int(rng.integers(0, 4))):
        bw, bh = rng.uniform(0.05, 0.5) * w, rng.uniform(0.05, 0.5) * h
        if 0.6 < min(bw, bh) / max(bw, bh) < 0.85:            # evita parecer a razão da carta
            bw *= 1.6
        ang = rng.uniform(0, math.pi)
        c, s = math.cos(ang), math.sin(ang)
        cx, cy = rng.uniform(0, w), rng.uniform(0, h)
        pts = np.array([[-bw / 2, -bh / 2], [bw / 2, -bh / 2], [bw / 2, bh / 2], [-bw / 2, bh / 2]])
        pts = pts @ np.array([[c, s], [-s, c]]) + [cx, cy]
        col = tuple(float(v) for v in rng.uniform(0, 255, 3))
        ov = canvas.copy()
        cv2.fillConvexPoly(ov, pts.astype(np.int32), col)
        a = rng.uniform(0.5, 1.0)
        canvas[:] = canvas * (1 - a) + ov * a
        if rng.random() < 0.6:
            stamp_sample(canvas, rng, cx, cy, max(bw, bh))
    if rng.random() < 0.25:                                   # e solto no fundo
        stamp_sample(canvas, rng, rng.uniform(0, w), rng.uniform(0, h), rng.uniform(60, 220))


# ============================================================== gerador de cena
ASPECTS = [(16, 9, .70), (4, 3, .10), (16, 10, .10), (21, 9, .05), (1, 1, .05)]


def quad_area(p):
    x, y = p[:, 0], p[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


class SynthGen:
    """Gera (imagem uint8 [384,640,3] RGB, linhas [x0,y0,x1,y1,cls, 8 coords dos cantos])."""

    def __init__(self, card_paths, back_paths=(), bg_paths=(), seed=0):
        self.cards = list(card_paths)
        self.backs = list(back_paths)
        self.bgs = list(bg_paths)
        self.seed = seed
        self.bank = CardBank()
        self._pbacks = []

    def _back(self, rng):
        if self.backs:
            return self.bank.get(self.backs[int(rng.integers(len(self.backs)))])
        if not self._pbacks:                                  # 8 variantes geradas uma vez
            r0 = np.random.default_rng(self.seed + 12345)
            self._pbacks = [procedural_back(r0, 300, 419) for _ in range(8)]
        return self._pbacks[int(rng.integers(len(self._pbacks)))]

    def sample(self, idx, epoch=0):
        rng = np.random.default_rng([self.seed, epoch, idx])
        # mesmo letterbox do content/sensor.js: escala uniforme, centrado em x, colado em y=0
        r = rng.random() * sum(a[2] for a in ASPECTS)
        for vw, vh, p in ASPECTS:
            r -= p
            if r <= 0:
                break
        s = min(DET_W / vw, DET_H / vh)
        cw, ch = int(round(vw * s)), int(round(vh * s))
        cw, ch = min(cw, DET_W), min(ch, DET_H)
        ox = int(round((DET_W - cw) / 2))

        canvas = make_background(rng, cw, ch, self.cards, self.bank, self.bgs)
        add_distractors(canvas, rng)

        n = int(rng.choice(np.arange(9), p=[.04, .30, .20, .15, .10, .07, .06, .04, .04]))
        hmax = 360.0 / max(1.0, math.sqrt(n / 2.0))
        owner = np.zeros((ch, cw), np.int16)
        masks, quads, dsts = [], [], []
        classes = []

        for _ in range(n):
            for _try in range(14):
                th = math.exp(rng.uniform(math.log(40), math.log(max(60, hmax))))
                tw = th * CARD_AR * rng.uniform(0.98, 1.02)
                u = rng.random()
                if u < 0.35:   ang = rng.normal(0, 8)                       # em pé
                elif u < 0.60: ang = rng.choice([90, 270]) + rng.normal(0, 8)  # carta "rested"
                else:          ang = rng.uniform(-180, 180)                 # livre
                k = rng.uniform(0, 0.15) if rng.random() < 0.6 else 0.0      # keystone
                pts = np.array([[-tw / 2 * (1 - k), -th / 2], [tw / 2 * (1 - k), -th / 2],
                                [tw / 2, th / 2], [-tw / 2, th / 2]])
                if rng.random() < 0.5:
                    pts = pts + rng.uniform(-0.06, 0.06, (4, 2)) * min(tw, th)  # perspectiva
                a = math.radians(ang)
                c, sn = math.cos(a), math.sin(a)
                pts = pts @ np.array([[c, sn], [-sn, c]])
                cx, cy = rng.uniform(-0.05, 1.05) * cw, rng.uniform(-0.05, 1.05) * ch
                dst = (pts + [cx, cy]).astype(np.float32)
                area = quad_area(dst)
                m = np.zeros((ch, cw), np.uint8)
                cv2.fillConvexPoly(m, np.round(dst).astype(np.int32), 1)
                if m.sum() < 0.55 * area:                       # muito fora do quadro
                    continue
                if any((m & mk).sum() > 0.4 * min(m.sum(), mk.sum()) for mk in masks):
                    continue                                    # sobreposição demais
                break
            else:
                continue

            cls = 1 if rng.random() < 0.15 else 0
            rgb, al = self._back(rng) if cls == 1 else self.bank.get(self.cards[int(rng.integers(len(self.cards)))])
            sw, sh = max(8, int(tw)), max(8, int(th))
            rgb = cv2.resize(rgb, (sw, sh), interpolation=cv2.INTER_AREA)
            al = cv2.resize(al, (sw, sh), interpolation=cv2.INTER_AREA)
            if cls == 0 and rng.random() < 0.4:
                rgb = center_cutout(rgb, rng)
            rgb = card_photometric(rgb, rng)
            a_f = al.astype(np.float32)[..., None] / 255.0
            tex = np.concatenate([rgb * a_f, a_f], axis=2)       # pré-multiplicado
            src = np.float32([[0, 0], [sw, 0], [sw, sh], [0, sh]])
            Hm = cv2.getPerspectiveTransform(src, dst)
            wp = cv2.warpPerspective(tex, Hm, (cw, ch), flags=cv2.INTER_LINEAR,
                                     borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            wa = wp[..., 3:4]
            canvas = canvas * (1 - wa) + wp[..., :3]
            owner[wa[..., 0] > 0.5] = len(quads) + 1
            masks.append(m)
            quads.append(area)
            dsts.append(dst)
            classes.append(cls)

        # oclusores (dedos/mãos/mangas) por cima das cartas
        if quads and rng.random() < 0.3:
            for _ in range(int(rng.integers(1, 3))):
                om = np.zeros((ch, cw), np.float32)
                ctr = (int(rng.uniform(0, cw)), int(rng.uniform(0, ch)))
                cv2.ellipse(om, ctr, (int(rng.uniform(18, 70)), int(rng.uniform(10, 40))),
                            rng.uniform(0, 180), 0, 360, 1.0, -1)
                om = cv2.GaussianBlur(om, (0, 0), 2.0)
                skin = np.array([[224, 172, 150], [198, 134, 100], [141, 85, 60],
                                 [255, 219, 172], [20, 20, 25]], np.float32)[int(rng.integers(5))]
                canvas = canvas * (1 - om[..., None]) + (skin * rng.uniform(0.8, 1.1)) * om[..., None]
                owner[om > 0.5] = 0

        canvas = scene_degrade(canvas, rng)
        img = np.zeros((DET_H, DET_W, 3), np.float32)
        img[:ch, ox:ox + cw] = canvas
        img = jpeg_roundtrip(img, 92)                           # sensor.js: toDataURL('image/jpeg', .92)
        img = np.clip(img, 0, 255).astype(np.uint8)

        boxes = []
        for k in range(len(quads)):
            ys, xs = np.nonzero(owner == k + 1)
            if len(xs) == 0 or len(xs) < 0.25 * quads[k]:
                continue                                        # quase toda escondida
            x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
            if x1 - x0 < 14 or y1 - y0 < 14:
                continue
            corners = (dsts[k] + [ox, 0]).reshape(-1)          # 4 cantos TL,TR,BR,BL da carta inteira
            boxes.append([x0 + ox, y0, x1 + ox, y1, classes[k], *corners])
        return img, np.array(boxes, np.float32).reshape(-1, 13)


# ============================================================== alvos CenterNet
def gaussian_radius(h, w, min_overlap=0.7):
    """Raio da gaussiana do CornerNet/CenterNet (garante IoU >= min_overlap). h, w em células."""
    a1, b1, c1 = 1, h + w, w * h * (1 - min_overlap) / (1 + min_overlap)
    r1 = (b1 + math.sqrt(max(b1 ** 2 - 4 * a1 * c1, 0))) / 2
    a2, b2, c2 = 4, 2 * (h + w), (1 - min_overlap) * w * h
    r2 = (b2 + math.sqrt(max(b2 ** 2 - 4 * a2 * c2, 0))) / 2
    a3, b3, c3 = 4 * min_overlap, -2 * min_overlap * (h + w), (min_overlap - 1) * w * h
    r3 = (b3 + math.sqrt(max(b3 ** 2 - 4 * a3 * c3, 0))) / 2
    return min(r1, r2, r3)


def gaussian_patch(r):
    d = 2 * r + 1
    sigma = d / 6.0
    ys, xs = np.ogrid[-r:r + 1, -r:r + 1]
    return np.exp(-(xs * xs + ys * ys) / (2 * sigma * sigma))


def encode_targets(boxes, neigh=1, reg_thr=0.25):
    """boxes [[x0,y0,x1,y1,cls]] em pixels da entrada -> hm, wh, off, mask.

    wh/off são supervisionados em TODA célula onde a gaussiana >= reg_thr (e na vizinhança
    (2*neigh+1)^2 do centro), cada uma com o offset relativo à PRÓPRIA célula. Motivo: o JS
    não faz supressão de picos; toda célula com hm >= 0.3 vira uma caixa. Assim todas essas
    células decodificam a MESMA caixa e o NMS por IoU as funde (sem isso, células com hm alto
    e wh/off sem supervisão viram caixas lixo).
    """
    hm = np.zeros((NUM_CLS, OUT_H, OUT_W), np.float32)
    wh = np.zeros((2, OUT_H, OUT_W), np.float32)
    off = np.zeros((2, OUT_H, OUT_W), np.float32)
    mask = np.zeros((1, OUT_H, OUT_W), np.float32)
    quad = np.zeros((NUM_Q, OUT_H, OUT_W), np.float32)
    qmask = np.zeros((1, OUT_H, OUT_W), np.float32)   # só frentes (verso é simétrico: orientação ambígua)
    best = np.zeros((OUT_H, OUT_W), np.float32)          # gaussiana do dono atual da célula
    for row in boxes:
        x0, y0, x1, y1, c = row[:5]
        w, h = x1 - x0, y1 - y0
        fx, fy = (x0 + x1) / 2 / STRIDE, (y0 + y1) / 2 / STRIDE
        ci, cj = min(int(fx), OUT_W - 1), min(int(fy), OUT_H - 1)
        r = max(0, int(gaussian_radius(h / STRIDE, w / STRIDE)))
        g = gaussian_patch(r)
        left, right = min(ci, r), min(OUT_W - ci, r + 1)
        top, bottom = min(cj, r), min(OUT_H - cj, r + 1)
        gp = g[r - top:r + bottom, r - left:r + right]
        np.maximum(hm[int(c), cj - top:cj + bottom, ci - left:ci + right], gp,
                   out=hm[int(c), cj - top:cj + bottom, ci - left:ci + right])
        region = gp >= reg_thr
        region[max(0, top - neigh):top + neigh + 1, max(0, left - neigh):left + neigh + 1] = True
        ys, xs = np.nonzero(region)
        gy, gx, gv = ys + cj - top, xs + ci - left, gp[ys, xs]
        win = gv >= best[gy, gx]
        gy, gx, gv = gy[win], gx[win], gv[win]
        best[gy, gx] = gv
        mask[0, gy, gx] = 1
        wh[0, gy, gx], wh[1, gy, gx] = math.log(w / STRIDE), math.log(h / STRIDE)
        off[0, gy, gx], off[1, gy, gx] = fx - gx, fy - gy
        if len(row) >= 13:                                   # cantos relativos ao centro/tamanho da caixa
            q = (np.asarray(row[5:13], np.float32).reshape(4, 2) - [(x0 + x1) / 2, (y0 + y1) / 2]) / [w, h]
            quad[:, gy, gx] = q.reshape(-1)[:, None]
            qmask[0, gy, gx] = 1.0 if int(c) == 0 else 0.0
    return hm, wh, off, mask, quad, qmask


# ===================================================== decode (igual ao engine.js)
def iou_xyxy(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / max(ua, 1e-6)


def decode(hm, wh, off, quad=None, thr=DET_THRESH, nms_iou=NMS_IOU):
    """hm [C,H,W] (probabilidades), wh/off [2,H,W]. SEM max-pool de picos: toda célula >= thr
    vira candidato e só então NMS por IoU — exatamente o que engine.js faz."""
    cs, ys, xs = np.nonzero(hm >= thr)
    boxes = []
    for c, gy, gx in zip(cs, ys, xs):
        w = math.exp(wh[0, gy, gx]) * STRIDE
        h = math.exp(wh[1, gy, gx]) * STRIDE
        cx = (gx + off[0, gy, gx]) * STRIDE
        cy = (gy + off[1, gy, gx]) * STRIDE
        qd = None
        if quad is not None:
            q = quad[:, gy, gx].reshape(4, 2)
            qd = (np.array([cx, cy]) + q * [w, h]).reshape(-1)
        boxes.append((cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, float(hm[c, gy, gx]), int(c), qd))
    boxes.sort(key=lambda b: -b[4])
    keep = []
    for b in boxes:
        if all(iou_xyxy(k, b) < nms_iou for k in keep):
            keep.append(b)
    return keep


def match_metrics(preds, gts, thrs=(0.5, 0.75)):
    """preds: saída do decode(); gts: [[x0,y0,x1,y1,cls]] (linhas com cls<0 são padding)."""
    res = {t: [0, 0, 0] for t in thrs}       # tp, fp, fn
    ious, cerr = [], []
    gts = [g for g in gts if g[4] >= 0]
    for t in thrs:
        used = set()
        for p in preds:
            best, bj = 0.0, -1
            for j, g in enumerate(gts):
                if j in used or int(g[4]) != p[5]:
                    continue
                v = iou_xyxy(p, g)
                if v > best:
                    best, bj = v, j
            if best >= t:
                used.add(bj)
                res[t][0] += 1
                if t == thrs[0]:
                    ious.append(best)
                    g = gts[bj]
                    if p[5] == 0 and len(p) > 6 and p[6] is not None and len(g) >= 13:
                        gq, pq = np.asarray(g[5:13]).reshape(4, 2), np.asarray(p[6]).reshape(4, 2)
                        ch = (np.linalg.norm(gq[0] - gq[3]) + np.linalg.norm(gq[1] - gq[2])) / 2
                        cerr.append(float(np.linalg.norm(gq - pq, axis=1).mean() / max(ch, 1e-6)))
            else:
                res[t][1] += 1
        res[t][2] += len(gts) - len(used)
    return res, ious, cerr


def summarize(acc, ious):  # noqa
    out = {}
    for t, (tp, fp, fn) in acc.items():
        pr = tp / max(tp + fp, 1)
        rc = tp / max(tp + fn, 1)
        out[t] = (pr, rc, 2 * pr * rc / max(pr + rc, 1e-9))
    return out, float(np.mean(ious)) if ious else 0.0


# ================================================================== dataset
class SynthDataset:
    """Plain-object dataset (picklable no Windows). Gera tudo on-the-fly."""

    def __init__(self, gen, n, fixed=False, neigh=1):
        self.gen, self.n, self.fixed, self.neigh = gen, n, fixed, neigh
        self.epoch = 0

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        import torch
        img, boxes = self.gen.sample(i, 0 if self.fixed else self.epoch)
        hm, wh, off, mask, quad, qmask = encode_targets(boxes, self.neigh)
        gt = np.full((MAX_GT, 13), -1, np.float32)
        gt[:min(len(boxes), MAX_GT)] = boxes[:MAX_GT]
        x = torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1)))   # uint8
        return (x, torch.from_numpy(hm), torch.from_numpy(wh), torch.from_numpy(off),
                torch.from_numpy(mask), torch.from_numpy(quad), torch.from_numpy(qmask),
                torch.from_numpy(gt))


# ==================================================================== modelo
def make_model(arch="mobilenetv3", ch=96, pretrained=True):
    """Backbone timm (features_only) -> FPN leve até stride 8 -> 3 cabeças (hm/wh/off)."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import timm

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = timm.create_model(ARCHS[arch], pretrained=pretrained, features_only=True)
            red = self.backbone.feature_info.reduction()
            chans = self.backbone.feature_info.channels()
            self.idx = [max(i for i, r in enumerate(red) if r == s) for s in (8, 16, 32)]
            self.lat = nn.ModuleList([nn.Conv2d(chans[i], ch, 1) for i in self.idx])

            def smooth():
                return nn.Sequential(nn.Conv2d(ch, ch, 3, padding=1, bias=False),
                                     nn.BatchNorm2d(ch), nn.ReLU(inplace=True))
            self.sm4, self.sm3 = smooth(), smooth()

            def head(out, bias=0.0):
                h = nn.Sequential(nn.Conv2d(ch, 64, 3, padding=1), nn.ReLU(inplace=True),
                                  nn.Conv2d(64, out, 1))
                nn.init.constant_(h[-1].bias, bias)
                return h
            self.hm_head = head(NUM_CLS, -2.19)      # prior 0.1 (padrão CenterNet)
            self.wh_head = head(2)
            self.off_head = head(2)
            self.quad_head = head(NUM_Q)
            self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
            self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        def forward(self, x):                        # x: RGB 0..1 -> (hm_logits, wh, off, quad)
            f = self.backbone((x - self.mean) / self.std)
            c3, c4, c5 = (f[i] for i in self.idx)
            p5 = self.lat[2](c5)
            p4 = self.sm4(self.lat[1](c4) + F.interpolate(p5, scale_factor=2.0, mode="nearest"))
            p3 = self.sm3(self.lat[0](c3) + F.interpolate(p4, scale_factor=2.0, mode="nearest"))
            return self.hm_head(p3), self.wh_head(p3), self.off_head(p3), self.quad_head(p3)

    return Net()


def centernet_loss(hm_logit, wh, off, quad, t_hm, t_wh, t_off, t_mask, t_quad, t_qmask,
                   w_wh=1.0, w_off=1.0, w_quad=1.0):
    """Focal loss do CenterNet (penalty-reduced) + L1 de wh/off/quad só nas células de objeto."""
    import torch
    import torch.nn.functional as F
    x = hm_logit.float()
    p = torch.sigmoid(x)
    logp, log1mp = F.logsigmoid(x), F.logsigmoid(-x)          # estável em fp16/fp32
    pos = (t_hm >= 1.0).float()
    pos_loss = -(logp * (1 - p) ** 2 * pos).sum()
    neg_loss = -(log1mp * p ** 2 * (1 - t_hm) ** 4 * (1 - pos)).sum()
    l_hm = (pos_loss + neg_loss) / pos.sum().clamp(min=1.0)
    denom = t_mask.sum() * 2 + 1e-4
    l_wh = ((wh.float() - t_wh).abs() * t_mask).sum() / denom
    l_off = ((off.float() - t_off).abs() * t_mask).sum() / denom
    l_q = ((quad.float() - t_quad).abs() * t_qmask).sum() / (t_qmask.sum() * NUM_Q + 1e-4)
    return (l_hm + w_wh * l_wh + w_off * l_off + w_quad * l_q,
            (l_hm.item(), l_wh.item(), l_off.item(), l_q.item()))


# ==================================================================== treino
def split_cards(paths, seed):
    import random
    keys = sorted({card_key(p) for p in paths})
    rng = random.Random(seed)
    val = set(rng.sample(keys, max(1, len(keys) // 10)))
    tr = [p for p in paths if card_key(p) not in val]
    va = [p for p in paths if card_key(p) in val]
    return tr, va or tr


def build_gens(args):
    paths = list_images(args.cache)
    if not paths:
        sys.exit(f"Nenhuma imagem encontrada em {args.cache}. Rode o build_database.py primeiro.")
    tr, va = split_cards(paths, args.seed)
    backs, bgs = list_images(args.back), list_images(args.bg)
    print(f"  cartas: {len(paths)} imgs (treino {len(tr)} | validação {len(va)})")
    if backs:
        print(f"  versos: {len(backs)} | fundos reais: {len(bgs)}")
    else:
        print("  AVISO: sem --back; usando verso genérico procedural (classe 1 pouco confiável).")
    if not bgs:
        print("  (sem --bg: fundos 100% procedurais; passe --bg ./fundos para generalizar melhor)")
    return (SynthGen(tr, backs, bgs, seed=args.seed),
            SynthGen(va, backs, bgs, seed=args.seed + 7919))


def train(args):
    import torch
    from torch.utils.data import DataLoader

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        print("AVISO: CUDA não encontrado, usando CPU — vai demorar muito mais!")
    else:
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    amp = device == "cuda" and not args.no_amp
    torch.manual_seed(args.seed)

    print("Preparando geradores de dados sintéticos...")
    gen_tr, gen_va = build_gens(args)
    tr_ds = SynthDataset(gen_tr, args.samples, neigh=args.neigh)
    va_ds = SynthDataset(gen_va, args.val_samples, fixed=True, neigh=args.neigh)
    kw = dict(num_workers=args.workers, pin_memory=(device == "cuda"))
    tr_dl = DataLoader(tr_ds, batch_size=args.batch, shuffle=True, drop_last=True, **kw)
    va_dl = DataLoader(va_ds, batch_size=args.batch, shuffle=False, **kw)

    model = make_model(args.arch, args.neck, pretrained=not args.no_pretrained).to(device)
    n_par = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"  arch={args.arch} neck={args.neck}  {n_par:.2f}M parâmetros (~{n_par * 4:.1f} MB em fp32)")

    optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps_per_epoch = len(tr_dl)
    total = args.epochs * steps_per_epoch
    warm = max(1, int(args.warmup * steps_per_epoch))
    floor = 0.01

    def lr_lambda(s):      # warmup linear (por passo) + cosine annealing até 1% do LR
        if s < warm:
            return (s + 1) / warm
        t = (s - warm) / max(1, total - warm)
        return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * t))
    sched = torch.optim.lr_scheduler.LambdaLR(optim, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    os.makedirs(os.path.join(args.out, "models"), exist_ok=True)
    ckpt_path = os.path.join(args.out, "models", "det_checkpoint.pt")
    best, best_ep = -1.0, 0
    print(f"\nIniciando treino: {args.epochs} épocas x {args.samples} imgs, batch={args.batch}, "
          f"lr={args.lr}, amp={amp}\n")

    bad = 0
    for epoch in range(1, args.epochs + 1):
        tr_ds.epoch = epoch                  # novas amostras a cada época
        model.train()
        t0 = time.time()
        agg, nb = np.zeros(5), 0
        for step, (x, t_hm, t_wh, t_off, t_mask, t_quad, t_qmask, _) in enumerate(tr_dl):
            x = x.to(device, non_blocking=True).float() / 255.0
            t_hm, t_wh, t_off, t_mask, t_quad, t_qmask = (
                t.to(device, non_blocking=True) for t in (t_hm, t_wh, t_off, t_mask, t_quad, t_qmask))
            optim.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                hm_l, wh_p, off_p, q_p = model(x)
            loss, parts = centernet_loss(hm_l, wh_p, off_p, q_p, t_hm, t_wh, t_off, t_mask, t_quad, t_qmask,
                                         w_quad=args.w_quad)
            if not torch.isfinite(loss):
                bad += 1
                print(f"  ! loss não finita (passo {step}); pulando ({bad})")
                if bad > 20:
                    sys.exit("Loss divergiu. Reduza --lr (ex.: 2e-4) e tente de novo.")
                continue
            scaler.scale(loss).backward()
            scaler.unscale_(optim)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
            scaler.step(optim)
            scaler.update()
            sched.step()
            agg += [loss.item(), *parts]
            nb += 1
            if epoch == 1 and (step + 1) % 50 == 0:
                print(f"    passo {step + 1}/{steps_per_epoch}  loss={agg[0] / nb:.4f}")
        agg /= max(nb, 1)
        msg = (f"Época {epoch:3d}/{args.epochs}  loss={agg[0]:.4f} (hm={agg[1]:.3f} "
               f"wh={agg[2]:.3f} off={agg[3]:.3f} quad={agg[4]:.3f})  lr={sched.get_last_lr()[0]:.2e}  {time.time() - t0:.0f}s")

        if epoch % args.eval_every == 0 or epoch == args.epochs:
            m = evaluate(model, va_dl, device)
            (p5, r5, f5), (p7, r7, f7) = m["pr"][0.5], m["pr"][0.75]
            msg += (f"\n      val: P/R@0.5={p5:.1%}/{r5:.1%}  P/R@0.75={p7:.1%}/{r7:.1%}  "
                    f"IoU médio={m['miou']:.3f}  erro dos cantos={m['cerr']:.1%} da altura da carta")
            score = f5 + f7 - m["cerr"]
            if score > best:
                best, best_ep = score, epoch
                torch.save({"epoch": epoch, "model": model.state_dict(), "arch": args.arch,
                            "neck": args.neck, "f1_50": f5, "f1_75": f7}, ckpt_path)
                msg += "  ← melhor!"
        print(msg)

    print(f"\nMelhor época: {best_ep}  (F1@0.5+F1@0.75 = {best:.3f})\nCheckpoint: {ckpt_path}")
    return ckpt_path


def evaluate(model, dl, device):
    import torch
    model.eval()
    acc = {0.5: [0, 0, 0], 0.75: [0, 0, 0]}
    ious, cerrs = [], []
    with torch.no_grad():
        for x, _, _, _, _, _, _, gt in dl:
            hm_l, wh_p, off_p, q_p = model(x.to(device).float() / 255.0)
            hm = torch.sigmoid(hm_l.float()).cpu().numpy()
            wh_p, off_p, q_p, gt = (wh_p.float().cpu().numpy(), off_p.float().cpu().numpy(),
                                    q_p.float().cpu().numpy(), gt.numpy())
            for b in range(hm.shape[0]):
                res, io, ce = match_metrics(decode(hm[b], wh_p[b], off_p[b], q_p[b]), gt[b])
                cerrs += ce
                for t in acc:
                    for k in range(3):
                        acc[t][k] += res[t][k]
                ious += io
    pr, miou = summarize(acc, ious)
    return {"pr": pr, "miou": miou, "cerr": float(np.mean(cerrs)) if cerrs else 1.0}


# ================================================================== exportação
def export(args, ckpt_path):
    import torch
    import torch.nn as nn

    print("\nExportando para ONNX...")
    ck = torch.load(ckpt_path, map_location="cpu")
    model = make_model(ck["arch"], ck["neck"], pretrained=False)
    model.load_state_dict(ck["model"])
    model.eval()

    class ExportWrap(nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, image):               # image: RGB 0..1 [1,3,384,640]
            hm, wh, off, quad = self.inner(image)
            return torch.sigmoid(hm), wh, off, quad   # o JS compara hm direto com 0.3

    wrap = ExportWrap(model).eval()
    mdir = os.path.join(args.out, "models")
    os.makedirs(mdir, exist_ok=True)
    out_path = os.path.join(mdir, "det.onnx")
    backup = os.path.join(mdir, "det_swu_backup.onnx")
    if os.path.exists(out_path) and not os.path.exists(backup):
        shutil.copy2(out_path, backup)
        print(f"  det.onnx anterior salvo em {backup}")

    img, _ = build_gens(args)[1].sample(0)
    dummy = torch.from_numpy(img.transpose(2, 0, 1)[None].astype(np.float32) / 255.0)
    with torch.no_grad():
        ref = [t.numpy() for t in wrap(dummy)]

    torch.onnx.export(wrap, dummy, out_path, input_names=["image"],
                      output_names=["hm", "wh", "off", "quad"], opset_version=17, dynamo=False)

    import onnxruntime as ort
    sess = ort.InferenceSession(out_path, providers=["CPUExecutionProvider"])
    got = sess.run(None, {"image": dummy.numpy()})
    names = ("hm", "wh", "off", "quad")
    shapes = {n: tuple(g.shape) for n, g in zip(names, got)}
    want = {"hm": (1, NUM_CLS, OUT_H, OUT_W), "wh": (1, 2, OUT_H, OUT_W), "off": (1, 2, OUT_H, OUT_W),
            "quad": (1, NUM_Q, OUT_H, OUT_W)}
    if shapes != want:
        sys.exit(f"ERRO: shapes {shapes} != contrato {want}. NÃO use este det.onnx.")
    for n, r, g in zip(names, ref, got):
        print(f"  {n}: onnx vs torch max abs diff = {float(np.abs(r - g).max()):.6f}")
    if not (0.0 <= got[0].min() and got[0].max() <= 1.0):
        sys.exit("ERRO: hm fora de [0,1] — sigmoid não foi aplicada no grafo.")
    print(f"  det.onnx salvo: {out_path} ({os.path.getsize(out_path) / 1e6:.1f} MB)  [contrato OK]")
    return out_path


# ===================================================== comparação em frames reais
def letterbox(rgb):
    """Igual a detectFrame() do sensor.js: escala uniforme, centrado em x, colado em y=0."""
    vh, vw = rgb.shape[:2]
    s = min(DET_W / vw, DET_H / vh)
    cw, ch = int(round(vw * s)), int(round(vh * s))
    ox = int(round((DET_W - cw) / 2))
    out = np.zeros((DET_H, DET_W, 3), np.float32)
    out[:ch, ox:ox + cw] = cv2.resize(rgb, (cw, ch), interpolation=cv2.INTER_AREA)
    return np.clip(jpeg_roundtrip(out, 92), 0, 255).astype(np.uint8)


def run_onnx(sess, img):
    x = img.transpose(2, 0, 1)[None].astype(np.float32) / 255.0
    names = [o.name for o in sess.get_outputs()]
    out = dict(zip(names, sess.run(None, {"image": x})))
    q = out["quad"][0] if "quad" in out else None          # det.onnx antigo não tem `quad`
    return decode(out["hm"][0], out["wh"][0], out["off"][0], q)


def rectify(img, quad, size=224):
    """Endireita a carta (perspectiva) para size x size. Referência em Python do que o
    sensor.js faz no navegador; o recorte antigo era a caixa esticada para 224x224."""
    src = np.float32(quad).reshape(4, 2)
    dst = np.float32([[0, 0], [size, 0], [size, size], [0, size]])
    return cv2.warpPerspective(img, cv2.getPerspectiveTransform(src, dst), (size, size),
                               flags=cv2.INTER_LINEAR)


def crop_strips(img, dets, size=112, maxn=6):
    """Duas fileiras: recorte antigo (caixa esticada) e recorte endireitado pelos cantos."""
    strip = np.zeros((2 * size, maxn * size, 3), np.uint8)
    for k, d in enumerate([d for d in dets if d[5] == 0][:maxn]):
        x0, y0, x1, y1 = (int(round(v)) for v in d[:4])
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(DET_W, x1), min(DET_H, y1)
        if x1 - x0 >= 4 and y1 - y0 >= 4:
            strip[:size, k * size:(k + 1) * size] = cv2.resize(img[y0:y1, x0:x1], (size, size))
        if d[6] is not None:
            strip[size:, k * size:(k + 1) * size] = rectify(img, d[6], size)
    return strip


def timing(sess, img, n=15):
    x = img.transpose(2, 0, 1)[None].astype(np.float32) / 255.0
    sess.run(None, {"image": x})
    t0 = time.time()
    for _ in range(n):
        sess.run(None, {"image": x})
    return (time.time() - t0) / n * 1000


def compare_real(args, new_path):
    import onnxruntime as ort
    frames = list_images(args.val_frames)
    if not frames:
        print(f"  (nenhum frame em {args.val_frames})")
        return
    old_path = args.old_det or os.path.join(args.out, "models", "det_swu_backup.onnx")
    new = ort.InferenceSession(new_path, providers=["CPUExecutionProvider"])
    old = ort.InferenceSession(old_path, providers=["CPUExecutionProvider"]) if os.path.exists(old_path) else None
    odir = os.path.join(args.out, "models", "det_preview_real")
    os.makedirs(odir, exist_ok=True)
    n_new = n_old = 0
    for i, f in enumerate(frames):
        img = letterbox(np.asarray(Image.open(f).convert("RGB")))
        vis = np.ascontiguousarray(img.copy())
        dn = [b for b in run_onnx(new, img) if b[5] == 0]
        n_new += len(dn)
        for b in dn:
            cv2.rectangle(vis, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 255, 0), 2)
            cv2.putText(vis, f"{b[4]:.2f}", (int(b[0]) + 3, int(b[1]) + 14), 0, 0.5, (0, 255, 0), 1)
            if b[6] is not None:
                cv2.polylines(vis, [np.round(b[6]).reshape(4, 2).astype(np.int32)], True, (255, 255, 0), 2)
        if old is not None:
            do = [b for b in run_onnx(old, img) if b[5] == 0]
            n_old += len(do)
            for b in do:
                cv2.rectangle(vis, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (255, 0, 0), 1)
        strip = crop_strips(img, dn)
        pad = np.zeros((strip.shape[0], DET_W - strip.shape[1], 3), np.uint8)
        vis = np.concatenate([vis, np.concatenate([strip, pad], 1)], 0)
        Image.fromarray(vis).save(os.path.join(odir, f"{i:03d}_{os.path.splitext(os.path.basename(f))[0]}.png"))
    print(f"\nFrames reais: {len(frames)}  | frentes detectadas: novo={n_new}"
          + (f"  antigo={n_old}" if old is not None else ""))
    print(f"  imagens em {odir}  (verde = caixa nova, amarelo = cantos, vermelho = antigo;\n"
          f"  fileira de baixo: recorte antigo (caixa esticada) e recorte endireitado pelos cantos)")
    if old is not None:
        print(f"  latência CPU nativa: novo={timing(new, img):.0f} ms  antigo={timing(old, img):.0f} ms "
              f"(WASM no navegador é bem mais lento; compare a razão)")


# ===================================================== preview e selftest (sem torch)
def preview(args):
    gen, _ = build_gens(args)
    odir = os.path.join(args.out, "models", "det_preview")
    os.makedirs(odir, exist_ok=True)
    cols = [(0, 255, 0), (60, 120, 255)]
    for i in range(args.preview):
        img, boxes = gen.sample(i)
        hm = encode_targets(boxes, args.neigh)[0]
        heat = cv2.resize(hm.max(0), (DET_W, DET_H), interpolation=cv2.INTER_NEAREST)
        dark = (img * 0.45).astype(np.float32)
        dark[..., 0] += heat * 255 * 0.8
        left = np.ascontiguousarray(img.copy())
        dets = []
        for row in boxes:
            x0, y0, x1, y1, c = row[:5]
            cv2.rectangle(left, (int(x0), int(y0)), (int(x1), int(y1)), cols[int(c)], 2)
            cv2.polylines(left, [np.round(row[5:13]).reshape(4, 2).astype(np.int32)], True, (255, 255, 0), 1)
            dets.append((x0, y0, x1, y1, 1.0, int(c), row[5:13]))
        top = np.concatenate([left, np.clip(dark, 0, 255).astype(np.uint8)], 1)
        strip = crop_strips(img, dets)
        pad = np.zeros((strip.shape[0], top.shape[1] - strip.shape[1], 3), np.uint8)
        Image.fromarray(np.concatenate([top, np.concatenate([strip, pad], 1)], 0)).save(
            os.path.join(odir, f"sample_{i:02d}.png"))
    print(f"{args.preview} amostras em {odir}  (amarelo = 4 cantos; fileiras de baixo = recorte "
          f"antigo vs endireitado)")


def selftest(args):
    """Confere encode_targets -> decode (mesmo decode do engine.js): deve recuperar as caixas."""
    gen, _ = build_gens(args)
    acc = {0.5: [0, 0, 0], 0.75: [0, 0, 0]}
    ious, cerrs, nbox, t0 = [], [], 0, time.time()
    for i in range(args.selftest):
        img, boxes = gen.sample(i)
        assert img.shape == (DET_H, DET_W, 3) and img.dtype == np.uint8
        hm, wh, off, _, quad, _ = encode_targets(boxes, args.neigh)
        res, io, ce = match_metrics(decode(hm, wh, off, quad), boxes)
        for t in acc:
            for k in range(3):
                acc[t][k] += res[t][k]
        ious += io
        cerrs += ce
        nbox += len(boxes)
    dt = (time.time() - t0) / args.selftest
    pr, miou = summarize(acc, ious)
    print(f"selftest: {args.selftest} imgs, {nbox} caixas, {dt * 1000:.0f} ms/img (1 núcleo)")
    print(f"  recuperação via decode do JS: P/R@0.5 = {pr[0.5][0]:.1%}/{pr[0.5][1]:.1%}  "
          f"P/R@0.75 = {pr[0.75][0]:.1%}/{pr[0.75][1]:.1%}  IoU médio = {miou:.4f}  "
          f"erro dos cantos = {float(np.mean(cerrs)) if cerrs else -1:.5f} (fração da altura da carta)")


# ====================================================================== main
def main():
    ap = argparse.ArgumentParser(description="Treina o detector CenterNet do OP Sensor")
    ap.add_argument("--cache", required=True, help="Pasta .card-cache com as imagens das cartas")
    ap.add_argument("--out", default=".", help="Raiz do projeto; salva em <out>/models/ (padrão: .)")
    ap.add_argument("--epochs", type=int, default=30, help="Épocas (padrão: 30)")
    ap.add_argument("--samples", type=int, default=15000, help="Imagens sintéticas por época (padrão: 15000)")
    ap.add_argument("--val-samples", type=int, default=600, help="Imagens sintéticas de validação (padrão: 600)")
    ap.add_argument("--batch", type=int, default=32, help="Batch size (padrão: 32; reduza se der OOM)")
    ap.add_argument("--lr", type=float, default=5e-4, help="Learning rate (padrão: 5e-4)")
    ap.add_argument("--warmup", type=float, default=1.0, help="Épocas de warmup (padrão: 1)")
    ap.add_argument("--arch", default="mobilenetv3", choices=list(ARCHS), help="Backbone (padrão: mobilenetv3)")
    ap.add_argument("--w-quad", type=float, default=1.0, help="Peso da loss dos 4 cantos (padrão: 1.0)")
    ap.add_argument("--neck", type=int, default=96, help="Canais da FPN/cabeças (padrão: 96)")
    ap.add_argument("--neigh", type=int, default=1, help="Raio de supervisão de wh/off ao redor do centro (padrão: 1)")
    ap.add_argument("--workers", type=int, default=4, help="DataLoader workers (padrão: 4)")
    ap.add_argument("--eval-every", type=int, default=2, help="Avaliar a cada N épocas (padrão: 2)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--back", default=None, help="Imagem/pasta do verso da carta")
    ap.add_argument("--bg", default=None, help="Pasta de fundos reais sem cartas")
    ap.add_argument("--val-frames", default=None, help="Pasta de frames reais (só comparação, fora do treino)")
    ap.add_argument("--old-det", default=None, help="det.onnx antigo p/ comparação (padrão: models/det_swu_backup.onnx)")
    ap.add_argument("--no-pretrained", action="store_true", help="Não baixar pesos ImageNet (só testes offline)")
    ap.add_argument("--no-amp", action="store_true", help="Desliga precisão mista (fp16)")
    ap.add_argument("--smoke", action="store_true", help="Teste de fumaça: 3 épocas curtas")
    ap.add_argument("--preview", type=int, default=0, help="Só gera N amostras sintéticas com caixas e sai")
    ap.add_argument("--selftest", type=int, default=0, help="Só testa encode->decode em N amostras e sai")
    ap.add_argument("--eval-only", action="store_true", help="Reavalia/exporta o checkpoint existente")
    ap.add_argument("--export-only", action="store_true", help="Só exporta o checkpoint para ONNX")
    args = ap.parse_args()

    if args.preview:
        return preview(args)
    if args.selftest:
        return selftest(args)

    try:
        import torch, timm  # noqa
    except ImportError as e:
        sys.exit(f"Dependência faltando: {e}\nRode: pip install torch torchvision timm onnx onnxruntime opencv-python")

    ckpt_path = os.path.join(args.out, "models", "det_checkpoint.pt")
    if args.export_only or args.eval_only:
        if not os.path.exists(ckpt_path):
            sys.exit(f"Checkpoint não encontrado: {ckpt_path}")
    else:
        if args.smoke:
            args.epochs, args.samples, args.val_samples = 3, 256, 64
            args.batch, args.workers, args.eval_every, args.warmup = 8, 0, 1, 0.5
        print("=" * 60)
        print("OP Sensor — Treino do detector (CenterNet)")
        print("=" * 60)
        ckpt_path = train(args)
    out_path = export(args, ckpt_path)
    if args.val_frames:
        compare_real(args, out_path)
    print("\n✓ Pronto! Recarregue a extensão em chrome://extensions e teste num stream real.")


if __name__ == "__main__":
    main()
