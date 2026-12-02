# synthetic_gen/render.py
"""Drawing shapes on canvas and creating label maps - PIL-only, type-safe."""
import numpy as np
from PIL import Image, ImageDraw

def draw_flake_on_canvas(img, mask, polygon, layer, color):
    """
    Draw a filled polygon on a PIL RGB image and a separate PIL mask image.
    
    Parameters
    ----------
    img : PIL.Image (RGB)
    mask : PIL.Image (L)
    polygon : ndarray (N,2) - vertices
    layer : int - layer number (0-255)
    color : tuple of three ints (R,G,B)
    """
    # Convert to plain Python types to avoid PIL issues with numpy scalars
    pts = [(int(round(p[0])), int(round(p[1]))) for p in polygon]
    layer_int = int(layer)
    color_tuple = (int(color[0]), int(color[1]), int(color[2]))

    draw_img = ImageDraw.Draw(img)
    draw_img.polygon(pts, fill=color_tuple)

    draw_mask = ImageDraw.Draw(mask)
    draw_mask.polygon(pts, fill=layer_int)


def create_label_map(patch_size, shapes):
    """
    Create a label array (ndarray) from a list of shape dicts.
    
    shapes : list of dicts with 'polygon' (N,2) and 'layer' (int)
    """
    mask = Image.new('L', (patch_size, patch_size), 0)
    draw = ImageDraw.Draw(mask)
    for s in shapes:
        pts = [(int(round(p[0])), int(round(p[1]))) for p in s['polygon']]
        draw.polygon(pts, fill=int(s['layer']))
    return np.array(mask)