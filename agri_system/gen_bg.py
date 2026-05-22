from PIL import Image, ImageDraw, ImageFilter
import random, os

W, H = 1400, 900
img = Image.new("RGB", (W, H))
draw = ImageDraw.Draw(img)

for y in range(H):
    t = y / H
    r = int(8  + t * 18)
    g = int(32 + t * 50)
    b = int(20 + t * 28)
    draw.line([(0, y), (W, y)], fill=(r, g, b))

for i in range(25):
    x_start = int(i * W / 24)
    brightness = max(18, 50 - i)
    draw.line([(x_start, H), (int(W//2 + (x_start - W//2)*0.08), int(H*0.52))],
              fill=(20, brightness, 22), width=2)

for j in range(18):
    y_pos = int(H * 0.52 + j * H * 0.028)
    b2 = max(15, 48 - j*2)
    draw.line([(0, y_pos), (W, y_pos)], fill=(15, b2, 18), width=max(1, j//4+1))

def add_glow(base, cx, cy, radius, color_rgb, max_alpha=40):
    glow = Image.new("RGBA", (W, H), (0,0,0,0))
    gd = ImageDraw.Draw(glow)
    for r in range(radius, 0, -max(1, radius//30)):
        a = int(max_alpha * (1 - r/radius)**1.8)
        gd.ellipse([cx-r, cy-r, cx+r, cy+r], fill=(*color_rgb, a))
    return Image.alpha_composite(base.convert("RGBA"), glow).convert("RGB")

img = add_glow(img, -50, -50, 400, (100, 220, 80), 35)
img = add_glow(img, W+50, int(H*0.25), 350, (50, 180, 70), 28)
img = add_glow(img, int(W*0.5), int(H*0.45), 250, (80, 200, 60), 20)

random.seed(7)
for _ in range(200):
    x = random.randint(0, W)
    y = random.randint(0, int(H*0.65))
    r = random.randint(1, 5)
    br = random.randint(100, 255)
    al = random.randint(50, 180)
    glow_p = Image.new("RGBA", (W, H), (0,0,0,0))
    gp = ImageDraw.Draw(glow_p)
    gp.ellipse([x-r, y-r, x+r, y+r], fill=(br//2, br, br//3, al))
    img = Image.alpha_composite(img.convert("RGBA"), glow_p).convert("RGB")

vig = Image.new("RGBA", (W, H), (0,0,0,0))
vd = ImageDraw.Draw(vig)
for i in range(180):
    a = int(140 * (i/180)**2)
    vd.rectangle([0,0,i,H], fill=(0,0,0,a))
    vd.rectangle([W-i,0,W,H], fill=(0,0,0,a))
    vd.rectangle([0,H-i,W,H], fill=(0,0,0,a))
img = Image.alpha_composite(img.convert("RGBA"), vig).convert("RGB")
img = img.filter(ImageFilter.GaussianBlur(0.8))

img.save(r"E:\downloads2\Smart_Agri_DSS\agri_system\assets\background.png")
print("Background saved!")