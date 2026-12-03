# -*- coding: utf-8 -*-
"""
千问大小姐 · 视频生成器
=========================

读一集 `scenes.json`，生成：成片 mp4 + 封面用的底图 + srt 字幕。
不需要任何视频大模型：画面是 Pillow 逐帧画的，配音是 Edge TTS，合成是 ffmpeg。

用法：
    pip install -r requirements.txt
    python src/make_video.py episodes/ep01-流落在外

目录约定：
    assets/立绘/*.jpg   角色素材（建议 1216×2048 竖图，白底或浅底）
    episodes/<集>/scenes.json   这一集的台词与画面编排
    episodes/<集>/ep.mp4        输出
"""
import asyncio
import json
import math
import os
import random
import subprocess
import sys
import tempfile
import wave

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

# ---------------------------------------------------------------- 基本参数
W, H, FPS, SR = 1920, 1080, 30, 44100
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FONT_BD = os.environ.get("FONT_BD", "C:/Windows/Fonts/msyhbd.ttc")   # 思源黑体 Bold 也行
FONT_RG = os.environ.get("FONT_RG", "C:/Windows/Fonts/msyh.ttc")

COLORS = {
    "gold":   (244, 200, 110),
    "pink":   (245, 158, 178),
    "cyan":   (139, 216, 205),
    "mint":   (150, 230, 190),
    "white":  (255, 255, 255),
    "purple": (196, 178, 255),
}

CARD_X, CARD_Y, CARD_H, RADIUS = 1180, 66, 948, 26


# ---------------------------------------------------------------- 工具
def ffmpeg_exe():
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return "ffmpeg"


def font(path, size):
    return ImageFont.truetype(path, size)


def load_figure(path):
    """裁掉立绘顶部标题和底部水印。"""
    im = Image.open(path).convert("RGB")
    w, h = im.size
    return im.crop((int(w * 0.018), int(h * 0.095), int(w * 0.982), int(h * 0.950)))


def rounded_mask(size, r):
    m = Image.new("L", size, 0)
    ImageDraw.Draw(m).rounded_rectangle([0, 0, size[0] - 1, size[1] - 1], r, fill=255)
    return m


def build_background(path, target_mean=118.0):
    """照片 → 模糊、统一亮度、压暗、轻微紫调，做成能压字的背景。"""
    im = Image.open(path).convert("RGB")
    tw, th = int(W * 1.35), int(H * 1.35)
    s = max(tw / im.width, th / im.height)
    im = im.resize((int(im.width * s) + 1, int(im.height * s) + 1), Image.LANCZOS)
    im = im.crop(((im.width - tw) // 2, (im.height - th) // 2,
                  (im.width - tw) // 2 + tw, (im.height - th) // 2 + th))
    im = im.filter(ImageFilter.GaussianBlur(26))
    g = np.asarray(im.convert("L")).astype(np.float32)
    k = target_mean / max(1.0, g.mean())
    a = np.asarray(im).astype(np.float32) * k * 0.80 + 10
    a[..., 2] = a[..., 2] * 0.94 + 14
    a[..., 0] = a[..., 0] * 1.01
    im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    yy = np.arange(th) / th
    xx = np.arange(tw) / tw
    v = 1 - 0.30 * np.exp(-((yy - 0.5) ** 2) / (2 * 0.46 ** 2))
    hx = 1 - 0.22 * np.exp(-((xx - 0.24) ** 2) / (2 * 0.34 ** 2))
    m = v[:, None] * hx[None, :]
    a = np.asarray(im).astype(np.float32) * m[..., None]
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).convert("RGBA")


def wrap(text, fnt, maxw, draw):
    lines, cur = [], ""
    for ch in text:
        if draw.textlength(cur + ch, font=fnt) > maxw and cur:
            cut = len(cur)
            for j in range(len(cur) - 1, max(0, len(cur) - 8), -1):
                if cur[j] in "。，！？…；、, ":
                    cut = j + 1
                    break
            lines.append(cur[:cut])
            cur = cur[cut:]
        cur += ch
    if cur:
        lines.append(cur)
    return lines


def make_particles(n, seed):
    rnd = random.Random(seed)
    return [dict(x=rnd.uniform(0, W), y=rnd.uniform(-H, H), sp=rnd.uniform(24, 70),
                 sz=rnd.uniform(7, 17), ph=rnd.uniform(0, 6.28),
                 kind=rnd.choice(["heart", "petal"]), al=rnd.randint(40, 110))
            for _ in range(n)]


def _heart(d, cx, cy, s, fill):
    pts = []
    for i in range(28):
        t = i / 28 * 2 * math.pi
        x = 16 * math.sin(t) ** 3
        y = -(13 * math.cos(t) - 5 * math.cos(2 * t) - 2 * math.cos(3 * t) - math.cos(4 * t))
        pts.append((cx + x * s / 16, cy + y * s / 16))
    d.polygon(pts, fill=fill)


def draw_particles(layer, parts, t, color):
    d = ImageDraw.Draw(layer, "RGBA")
    for p in parts:
        y = (p["y"] + p["sp"] * t) % (H + 200) - 100
        x = p["x"] + 26 * math.sin(t * 0.7 + p["ph"])
        a = max(0, min(255, int(p["al"] * (0.55 + 0.45 * math.sin(t * 1.6 + p["ph"])))))
        if p["kind"] == "heart":
            _heart(d, x, y, p["sz"], color + (a,))
        else:
            d.ellipse([x, y, x + p["sz"] * 0.8, y + p["sz"] * 0.45], fill=color + (a,))


# ---------------------------------------------------------------- 配音
def synthesize(lines, voice, rate, pitch, workdir):
    import edge_tts
    ff = ffmpeg_exe()
    pcm = [np.zeros(int(SR * 0.30), np.int16)]
    durs = []
    for i, txt in enumerate(lines):
        mp3 = os.path.join(workdir, f"line{i}.mp3")
        asyncio.run(edge_tts.Communicate(txt, voice, rate=rate, pitch=pitch).save(mp3))
        raw = subprocess.run([ff, "-v", "quiet", "-i", mp3, "-f", "s16le", "-acodec", "pcm_s16le",
                              "-ac", "1", "-ar", str(SR), "-"], capture_output=True).stdout
        a = np.frombuffer(raw, np.int16).copy()
        durs.append(len(a) / SR)
        pcm += [a, np.zeros(int(SR * 0.28), np.int16)]
    out = np.clip(np.concatenate(pcm).astype(np.float32) * 1.30, -32000, 32000).astype(np.int16)
    wav = os.path.join(workdir, "audio.wav")
    with wave.open(wav, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(out.tobytes())
    return wav, durs


# ---------------------------------------------------------------- 主流程
def build(epdir):
    cfg_path = os.path.join(epdir, "scenes.json")
    cfg = json.load(open(cfg_path, encoding="utf-8"))
    scenes = cfg["scenes"]
    voice = cfg.get("voice", "zh-CN-XiaoyiNeural")
    rate = cfg.get("rate", "+6%")
    pitch = cfg.get("pitch", "+4Hz")
    out_name = cfg.get("output", "ep.mp4")

    work = tempfile.mkdtemp(prefix="qwen_")
    wav, durs = synthesize([s["say"] for s in scenes], voice, rate, pitch, work)
    print("每句时长:", [round(d, 2) for d in durs])

    fig0 = load_figure(os.path.join(ROOT, "assets/立绘", scenes[0]["poses"][0]))
    card_w = int(CARD_H * fig0.width / fig0.height)
    mask = rounded_mask((card_w, CARD_H), RADIUS)

    bgs = [build_background(os.path.join(ROOT, "assets/背景", s["bg"])) for s in scenes]
    figs = {}
    for s in scenes:
        for p in s["poses"]:
            if p not in figs:
                figs[p] = load_figure(os.path.join(ROOT, "assets/立绘", p)).resize(
                    (card_w, CARD_H), Image.LANCZOS).convert("RGBA")

    f_title = {sz: font(FONT_BD, sz) for sz in (110, 96, 84, 76)}
    f_body = font(FONT_RG, 44)
    f_meta = font(FONT_RG, 22)

    deco = Image.new("RGBA", (card_w + 120, CARD_H + 120), (0, 0, 0, 0))
    ImageDraw.Draw(deco).rounded_rectangle([62, 66, 62 + card_w, 66 + CARD_H], RADIUS + 2,
                                           fill=(0, 0, 0, 165))
    deco = deco.filter(ImageFilter.GaussianBlur(22))
    border = Image.new("RGBA", (card_w + 12, CARD_H + 12), (0, 0, 0, 0))
    ImageDraw.Draw(border).rounded_rectangle([3, 3, card_w + 8, CARD_H + 8], RADIUS + 4,
                                             outline=(226, 196, 138, 205), width=3)

    starts, acc = [], 0.0
    for d in durs:
        starts.append(acc)
        acc += d + 0.28
    total = acc
    nframes = int(total * FPS)
    print(f"共 {nframes} 帧 / {total:.1f} 秒")

    out_path = os.path.join(epdir, out_name)
    cmd = [ffmpeg_exe(), "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
           "-r", str(FPS), "-i", "-", "-i", wav,
           "-c:v", "libx264", "-preset", "medium", "-crf", "19", "-pix_fmt", "yuv420p",
           "-c:a", "aac", "-b:a", "160k", "-shortest", out_path]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    parts = make_particles(cfg.get("particles", 26), cfg.get("seed", 7))
    for fi in range(nframes):
        t = fi / FPS
        si = max(0, max(i for i, st in enumerate(starts) if st <= t + 1e-6))
        sc = scenes[si]
        local = t - starts[si]
        dur = durs[si] + 0.28
        prog = max(0.0, min(1.0, local / max(dur, 0.01)))

        z = 1.0 + 0.10 * prog
        src = bgs[si].resize((int(W * z), int(H * z)), Image.BILINEAR)
        ox = (src.width - W) // 2 + int(18 * math.sin(prog * 3.0))
        oy = (src.height - H) // 2
        frame = src.crop((ox, oy, ox + W, oy + H)).convert("RGBA")

        beat = 0 if prog < 0.52 else 1
        cur = sc["poses"][min(beat, len(sc["poses"]) - 1)]
        fig = figs[cur].copy()

        scale = 1.0 + 0.014 * math.sin(2 * math.pi * (t / 2.6) + si)
        sy, sx = scale, scale
        since = (prog - 0.52) * dur
        if 0 <= since < 0.16:
            k = 1 - since / 0.16
            sy *= 1 + 0.05 * k
            sx *= 1 - 0.03 * k
        nw, nh = int(card_w * sx), int(CARD_H * sy)
        fig = fig.resize((nw, nh), Image.BILINEAR)
        fig = fig.rotate(0.55 * math.sin(2 * math.pi * (t / 3.4) + si * 1.7),
                         resample=Image.BICUBIC, expand=False)
        fig.putalpha(rounded_mask(fig.size, RADIUS))

        card = Image.new("RGBA", (card_w + 12, CARD_H + 12), (0, 0, 0, 0))
        card.alpha_composite(fig, ((card_w + 12 - nw) // 2, (CARD_H + 12 - nh) // 2))
        card.alpha_composite(border, (0, 0))

        dy = int(4 * math.sin(2 * math.pi * t / 3.0 + si))
        frame.alpha_composite(deco, (CARD_X - 62, CARD_Y - 66 + dy))
        frame.alpha_composite(card, (CARD_X - 6, CARD_Y - 6 + dy))

        pl = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        col = COLORS.get(sc.get("color", "gold"), COLORS["gold"])
        draw_particles(pl, parts, t, (245, 158, 178) if col in (COLORS["pink"], COLORS["white"])
                       else (235, 226, 240))
        frame = Image.alpha_composite(frame, pl)

        d = ImageDraw.Draw(frame, "RGBA")
        fade = min(1.0, local / 0.30)
        lines = sc["title"].split("\n")
        longest = max(len(x) for x in lines)
        size = 110 if longest <= 4 else (96 if longest <= 5 else 84)
        ft = f_title[size]
        y = 268 + int((1 - fade) * 14)
        for ln in lines:
            d.text((92, y), ln, font=ft, fill=col + (int(255 * fade),))
            y += int(size * 0.98)
        d.text((96, y + 34), sc["body"], font=f_body, fill=(238, 234, 246, int(232 * fade)))
        d.text((W - 520, H - 52), cfg.get("watermark", "千问大小姐 · 非官方同人 · AI生成"),
               font=f_meta, fill=(214, 208, 228, 120))

        proc.stdin.write(frame.convert("RGB").tobytes())
        if fi % 300 == 0:
            print(f"  {fi}/{nframes}", flush=True)

    proc.stdin.close()
    proc.wait()
    if proc.returncode != 0:
        raise SystemExit("ffmpeg 失败")

    fmt = lambda x: f"{int(x // 3600):02d}:{int(x % 3600 // 60):02d}:{int(x % 60):02d},{int(x % 1 * 1000):03d}"
    with open(os.path.join(epdir, "ep.srt"), "w", encoding="utf-8") as f:
        for i, (s, d0) in enumerate(zip(scenes, durs), 1):
            a = starts[i - 1]
            f.write(f"{i}\n{fmt(a)} --> {fmt(a + d0)}\n{s['say']}\n\n")
    print("完成 →", out_path)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("用法: python src/make_video.py episodes/ep01-流落在外")
    build(sys.argv[1].rstrip("/\\"))
