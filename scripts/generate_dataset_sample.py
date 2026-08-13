from PIL import Image, ImageDraw
import os

OUT_DIR = os.path.join(os.path.dirname(__file__), '..', 'dataset_sample')
os.makedirs(OUT_DIR, exist_ok=True)

def draw_face(draw, w, h, variant=0):
    # head
    draw.ellipse((8, 8, w-8, h-8), fill=(240, 200, 180))
    # eyes
    eye_y = h//3
    draw.ellipse((w//3-12, eye_y-10, w//3-2, eye_y+2), fill=(40,40,40))
    draw.ellipse((2*w//3-12, eye_y-10, 2*w//3-2, eye_y+2), fill=(40,40,40))
    # mouth
    mouth_y = 2*h//3
    if variant % 3 == 0:
        draw.arc((w//3, mouth_y-8, 2*w//3, mouth_y+12), start=0, end=180, fill=(120,0,0), width=3)
    elif variant % 3 == 1:
        draw.line((w//3, mouth_y+6, 2*w//3, mouth_y+6), fill=(120,0,0), width=4)
    else:
        draw.arc((w//3, mouth_y-2, 2*w//3, mouth_y+20), start=180, end=360, fill=(120,0,0), width=3)

def make_image(path, variant=0):
    size = (160, 160)
    img = Image.new('RGB', size, (255,255,255))
    draw = ImageDraw.Draw(img)
    draw_face(draw, size[0], size[1], variant=variant)
    img.save(path, quality=85)

def main():
    for i in range(1,6):
        fname = f"sample_{i}.jpg"
        p = os.path.join(OUT_DIR, fname)
        make_image(p, variant=i)
        print('Wrote', p)

if __name__ == '__main__':
    main()
