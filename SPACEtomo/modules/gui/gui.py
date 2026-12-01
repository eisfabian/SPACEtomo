#!/usr/bin/env python
# ===================================================================
# ScriptName:   SPACEtomo_functions_gui
# Purpose:      Functions necessary to run SPACEtomo and that can be run externally without SerialEM.
#               More information at http://github.com/eisfabian/PACEtomo
# Author:       Fabian Eisenstein
# Created:      2024/04/26
# Revision:     v1.3
# Last Change:  2026/12/01: keyboard shortcuts ignored while typing in input fields or a file dialog is open
#               2026/11/30: a failing deferred action no longer stops the render loop, queue cleared when a GUI closes
#               2025/08/24: finalized new target overlay draw function
#               2025/03/14: added dense pattern icon
#               2025/03/07: added more icons, added toggled button theme
#               2024/12/20: added arrow icons for cursor
#               2024/11/20: added a variety of icons, removed static tag from info box
#               2024/08/09: moved most classes to their own module
#               2024/08/08: added coordinate conversion in MMap class
#               2024/07/30: added combo type to Menu
#               2024/06/05: added Menu class
#               2024/06/04: added status box
#               2024/06/03: added contingency for mrc files containing multiple montages, added info box
#               2024/05/31: added status line, fixed tiles bounds
#               2024/05/30: added rescaling, fixed tile_bounds
#               2024/05/29: outsourced plot clearing
#               2024/05/23: added labels to plot boxes, added padding to edge tiles, added loading of mrc files, fixed tile bounds
#               2024/05/10: added map class
#               2024/04/26
# ===================================================================

import time
import inspect
import numpy as np
from pathlib import Path
from PIL import Image, ImageDraw
Image.MAX_IMAGE_PIXELS = None
from skimage import transform, draw
import dearpygui.dearpygui as dpg
from importlib.resources import files

IMG_DIR = files('SPACEtomo.img')

### THREAD-SAFE DEFERRED ACTION QUEUE ###
# DPG item creation/deletion from callback threads races with the renderer
# and causes segfaults or "incompatible parent" errors. Use defer_to_main()
# from callback threads, and call flush_deferred() in the render loop.

_deferred_actions: list = []

def defer_to_main(fn, *args, **kwargs):
    """Schedule a callable to run on the main/render thread."""
    _deferred_actions.append((fn, args, kwargs))

def flush_deferred():
    """Execute queued actions. Must be called from the render thread.
    Only processes actions queued before this call, so that actions
    appended during execution (e.g. _adjust_position from show) are
    deferred to the next frame — allowing a render in between."""
    n = len(_deferred_actions)
    for _ in range(n):
        fn, args, kwargs = _deferred_actions.pop(0)
        try:
            fn(*args, **kwargs)
        except Exception as err:        # Runs inside the render loop: an exception would close the GUI
            import traceback
            from SPACEtomo.modules.utils import log
            log(f"ERROR: GUI action {getattr(fn, '__name__', fn)} failed: {err}")
            log(f"DEBUG: {traceback.format_exc()}")

def clear_deferred():
    """Drops queued actions when a GUI closes (item IDs restart in a new DearPyGui context, leftover deletes could hit other items)."""
    _deferred_actions.clear()

### KEYBOARD SHORTCUTS ###

def isTyping():
    """Checks if an input field is being edited (focused alone is not enough: DearPyGui reports the first input as focused before any click)."""

    # File dialogs (their file name box is not a separate item)
    if any(dpg.does_item_exist(dialog) and dpg.is_item_shown(dialog) for dialog in _file_dialogs):
        return True

    item = dpg.get_focused_item()
    if not item or not dpg.does_item_exist(item):
        return False
    item_type = dpg.get_item_type(item).split("::")[-1]
    return item_type.startswith(("mvInput", "mvDrag", "mvSlider")) and bool(dpg.is_item_active(item))

def shortcutGuard(callback):
    """Wraps a key press callback to skip it while typing. Passes (sender, app_data, user_data) like DearPyGui, cut to the callback's positional parameters."""

    params = inspect.signature(callback).parameters.values()
    if any(param.kind == param.VAR_POSITIONAL for param in params):
        num_args = 3
    else:
        num_args = min(3, sum(param.kind in (param.POSITIONAL_ONLY, param.POSITIONAL_OR_KEYWORD) for param in params))

    def guarded(sender, app_data, user_data):
        if isTyping():
            return
        return callback(*(sender, app_data, user_data)[:num_args])
    return guarded

def addShortcut(key, callback, **kwargs):
    """Adds key press handler that does not fire while typing in an input field."""

    return dpg.add_key_press_handler(key, callback=shortcutGuard(callback), **kwargs)

### GUI CONFIG ###

COLORS = {
    "heading":  (255, 200, 0, 255), # yellow #ffc800
    "error":    (200, 0, 0, 255),   # red
    "geo":      (238, 136, 68, 255),# orange
    "subtle":   (255, 255, 255, 64) # white, semi-transparent
}
THEME_COLORS = (
    (87, 138, 191, 255),    # blue
    (229, 242, 255, 255),   # light blue
    (59, 92, 128, 255),     # dark blue
    (138, 87, 191, 255),    # purple
    (200, 180, 255),        # light purple
    (92, 59, 128, 255),     # dark purple
    (87, 191, 138, 255),    # green
    (180, 255, 200, 255),   # light green
    (59, 128, 92, 255),     # dark green
)

ICON_SIZE = np.array((13, 13))

def configureGlobalTheme():
    """Sets global theme settings for all GUIs."""
    
    # Global theme
    with dpg.theme(tag="global_theme"):
        with dpg.theme_component(dpg.mvButton):
            dpg.add_theme_style(dpg.mvStyleVar_FrameRounding, 5, category=dpg.mvThemeCat_Core)
            dpg.add_theme_style(dpg.mvStyleVar_FramePadding, 5, 5)
        with dpg.theme_component(dpg.mvImageButton):
            dpg.add_theme_style(dpg.mvStyleVar_FrameRounding, 5, category=dpg.mvThemeCat_Core)
            dpg.add_theme_style(dpg.mvStyleVar_FramePadding, 5, 5)

        with dpg.theme_component(dpg.mvButton, enabled_state=False):
            dpg.add_theme_style(dpg.mvStyleVar_FrameRounding, 5, category=dpg.mvThemeCat_Core)
            dpg.add_theme_style(dpg.mvStyleVar_FramePadding, 5, 5)
            dpg.add_theme_color(dpg.mvThemeCol_Button, (32, 32, 32, 255), category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_ButtonHovered, (32, 32, 32, 255), category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_ButtonActive, COLORS["error"], category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_Text, (64, 64, 64, 255), category=dpg.mvThemeCat_Core)  

        # Checkboxes
        with dpg.theme_component(dpg.mvCheckbox):
            #dpg.add_theme_color(dpg.mvThemeCol_FrameBg, (32, 32, 32, 255), category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_CheckMark, COLORS["heading"], category=dpg.mvThemeCat_Core)
        with dpg.theme_component(dpg.mvCheckbox, enabled_state=False):
            dpg.add_theme_color(dpg.mvThemeCol_FrameBg, (32, 32, 32, 255), category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_CheckMark, (64, 64, 64, 255), category=dpg.mvThemeCat_Core)

        with dpg.theme_component(dpg.mvSliderInt):
            dpg.add_theme_color(dpg.mvThemeCol_SliderGrab, COLORS["heading"], category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_SliderGrabActive, COLORS["heading"], category=dpg.mvThemeCat_Core)
            dpg.add_theme_style(dpg.mvStyleVar_GrabRounding, 5, category=dpg.mvThemeCat_Core)

        with dpg.theme_component(dpg.mvCollapsingHeader):
            dpg.add_theme_color(dpg.mvThemeCol_Header, (0, 0, 0, 0), category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_HeaderHovered, (0, 0, 0, 0), category=dpg.mvThemeCat_Core)
            dpg.add_theme_color(dpg.mvThemeCol_HeaderActive, (0, 0, 0, 0), category=dpg.mvThemeCat_Core)

        # Tabs (REPLACE WITH TAB BUTTON THEME)
        #with dpg.theme_component(dpg.mvTab):
        #    dpg.add_theme_style(dpg.mvStyleVar_FramePadding, 100, 20)

        #    dpg.add_theme_color(dpg.mvThemeCol_Tab, (120, 120, 200))
        #    dpg.add_theme_color(dpg.mvThemeCol_TabHovered, (150, 150, 230))
        #    dpg.add_theme_color(dpg.mvThemeCol_TabActive, (180, 180, 255))
        #    dpg.add_theme_style(dpg.mvStyleVar_FrameRounding, 10)
        #    #dpg.add_theme_style(dpg.mvStyleVar_FramePadding, 10, 6)


    # Theme for large buttons
    with dpg.theme(tag="large_btn_theme"):
        with dpg.theme_component(dpg.mvButton):
            dpg.add_theme_style(dpg.mvStyleVar_FramePadding, 10, 10)
            dpg.add_theme_style(dpg.mvStyleVar_FrameBorderSize, 1)
            dpg.add_theme_color(dpg.mvThemeCol_Text, COLORS["heading"])

    # Theme for small buttons
    with dpg.theme(tag="small_btn_theme"):
        with dpg.theme_component(dpg.mvButton):
            dpg.add_theme_style(dpg.mvStyleVar_FramePadding, 1, 2)
            dpg.add_theme_style(dpg.mvStyleVar_FrameRounding, 5)
        with dpg.theme_component(dpg.mvImageButton):
            dpg.add_theme_style(dpg.mvStyleVar_FramePadding, 2, 2)
            dpg.add_theme_style(dpg.mvStyleVar_FrameRounding, 5)

    # Theme for active buttons
    with dpg.theme(tag="active_btn_theme"):
        with dpg.theme_component(dpg.mvButton):
            dpg.add_theme_color(dpg.mvThemeCol_Button, COLORS["heading"])
            dpg.add_theme_color(dpg.mvThemeCol_ButtonHovered, (np.array(COLORS["heading"]) * 0.9).astype(int).tolist())
            dpg.add_theme_color(dpg.mvThemeCol_ButtonActive, (np.array(COLORS["heading"]) * 0.8).astype(int).tolist())
        with dpg.theme_component(dpg.mvImageButton):
            dpg.add_theme_color(dpg.mvThemeCol_Button, COLORS["heading"])
            dpg.add_theme_color(dpg.mvThemeCol_ButtonHovered, (np.array(COLORS["heading"]) * 0.9).astype(int).tolist())
            dpg.add_theme_color(dpg.mvThemeCol_ButtonActive, (np.array(COLORS["heading"]) * 0.8).astype(int).tolist())

    # Theme for invisible buttons
    with dpg.theme(tag="invisible_btn_theme"):
        with dpg.theme_component(dpg.mvButton):
            dpg.add_theme_color(dpg.mvThemeCol_Button, (0, 0, 0, 0))
            dpg.add_theme_color(dpg.mvThemeCol_ButtonHovered, (0, 0, 0, 0))
            dpg.add_theme_color(dpg.mvThemeCol_ButtonActive, (0, 0, 0, 0))
            dpg.add_theme_color(dpg.mvThemeCol_Button, (0, 0, 0, 0))
        with dpg.theme_component(dpg.mvButton, enabled_state=False):
            dpg.add_theme_color(dpg.mvThemeCol_Button, (0, 0, 0, 0))
            dpg.add_theme_color(dpg.mvThemeCol_ButtonHovered, (0, 0, 0, 0))
            dpg.add_theme_color(dpg.mvThemeCol_ButtonActive, (0, 0, 0, 0))
            dpg.add_theme_color(dpg.mvThemeCol_Button, (0, 0, 0, 0))
            dpg.add_theme_color(dpg.mvThemeCol_Text, (255, 255, 255, 255), category=dpg.mvThemeCat_Core)  

    # Theme for tab buttons
    with dpg.theme(tag="tab_bar_theme"):
        with dpg.theme_component(dpg.mvButton):
            dpg.add_theme_color(dpg.mvThemeCol_Button, (0, 0, 0, 0))
            dpg.add_theme_color(dpg.mvThemeCol_ButtonHovered, COLORS["subtle"])
            dpg.add_theme_style(dpg.mvStyleVar_FrameRounding, 2)
        with dpg.theme_component(dpg.mvGroup):
            dpg.add_theme_style(dpg.mvStyleVar_ItemSpacing, 0, 0) # No spacing between tab buttons
            dpg.add_theme_color(dpg.mvThemeCol_FrameBg, (200, 0, 0, 255)) # No background for tab bar
    with dpg.theme(tag="tab_btn_sel_theme"):
        with dpg.theme_component(dpg.mvButton):
            dpg.add_theme_color(dpg.mvThemeCol_Button, COLORS["heading"])
            dpg.add_theme_color(dpg.mvThemeCol_ButtonHovered, COLORS["heading"])
            dpg.add_theme_color(dpg.mvThemeCol_ButtonActive, COLORS["heading"])
            dpg.add_theme_style(dpg.mvStyleVar_FrameRounding, 2)
            dpg.add_theme_color(dpg.mvThemeCol_Text, (0, 0, 0))


### END CONFIG ###

def cancel_callback():
    pass

def makeLogo(radius=100, stroke=3, oversampling=2):
    radius = radius * oversampling
    stroke = stroke * oversampling

    img = np.zeros([2 * radius, 2 * radius, 4])
    i, j = draw.disk((radius, radius), radius=radius, shape=img.shape[:2])
    img[i, j] = [0, 0, 0, 1]

    i, j = draw.disk((radius, radius), radius=radius - stroke, shape=img.shape[:2])
    gradient = np.array([(x - radius) / radius * np.array([0.965, 0.659, 0.098, 1])  + (1 - (x - radius) / radius) * np.array([0.788, 0.184, 0.157, 1]) for x in i])
    img[i, j] = gradient

    i, j = draw.disk((radius, radius + stroke - 1), radius=radius - stroke * 2, shape=img.shape[:2])
    img[i, j] = [0, 0, 0, 1]

    i, j = draw.disk((radius, radius + stroke - 1), radius=radius - stroke * 3, shape=img.shape[:2])
    img[i, j, :] = 0 

    img = img[radius:2 * radius, :, :]

    img = transform.rescale(img, (1/oversampling, 1/oversampling, 1), anti_aliasing=True)

    logo_text = np.flip(makeIco(), axis=0) / 255
    start_x, start_y = (np.array(img.shape[:2]) - np.array(logo_text.shape)) // 2 + np.array([-16, 0])
    img[start_x: start_x + logo_text.shape[0], start_y: start_y + logo_text.shape[1], :] = np.dstack([logo_text] * 4)

    logo = np.ravel(img[::-1])
    logo_dims = img.shape

    with dpg.texture_registry():
        dpg.add_static_texture(width=logo_dims[1], height=logo_dims[0], default_value=logo, tag="logo")

    return logo_dims

def drawTargetOverlay(draw_list, center_coords, beam_diameter, cam_dims, ta_rotation_beam, ta_rotation_fov, color_beam="#ffd700", color_fov="#578abf", color_alpha=1, max_tilt=60):
    """Draws target overlay using dpg.draw_list commands at specified position and scale."""
    
    # Convert hex colors to RGBA tuples for DearPyGui
    def hex_to_rgba(hex_color, alpha=1.0):
        hex_color = hex_color.lstrip('#')
        r = int(hex_color[0:2], 16)
        g = int(hex_color[2:4], 16) 
        b = int(hex_color[4:6], 16)
        return (r, g, b, int(255 * alpha))

    # Extract parameters
    beam_height = beam_diameter / np.cos(np.radians(max_tilt))
    beam_color = hex_to_rgba(color_beam, color_alpha)
    fov_color = hex_to_rgba(color_fov, color_alpha)
    thickness = 0.05 # Adjustable line thickness
    
    
    # Helper function to rotate point around center
    def rotate_point(px, py, cx, cy, angle_deg):
        angle_rad = np.radians(angle_deg - 90)
        cos_a, sin_a = np.cos(angle_rad), np.sin(angle_rad)
        dx, dy = px - cx, py - cy
        rx = dx * cos_a - dy * sin_a + cx
        ry = dx * sin_a + dy * cos_a + cy
        return rx, ry
    
    # Draw beam ellipse (stretched by max_tilt)
    beam_rx = beam_diameter / 2
    beam_ry = beam_height / 2
    
    # Create ellipse points for beam
    num_segments = 32
    beam_points = []
    for i in range(num_segments):
        angle = 2 * np.pi * i / num_segments
        px = center_coords[0] + beam_rx * np.cos(angle)
        py = center_coords[1] + beam_ry * np.sin(angle)
        # Rotate by tilt axis rotation for FOV
        px, py = rotate_point(px, py, center_coords[0], center_coords[1], -ta_rotation_beam)
        beam_points.append([px, py])
    
    # Draw beam outline
    dpg.draw_polyline(beam_points, closed=True, color=beam_color, thickness=thickness, parent=draw_list)
    
    # Draw camera rectangle
    cam_half_w = cam_dims[1] / 2
    cam_half_h = cam_dims[0] / 2
    
    # Rectangle corners
    rect_corners = [
        (center_coords[0] - cam_half_w, center_coords[1] - cam_half_h),
        (center_coords[0] + cam_half_w, center_coords[1] - cam_half_h),
        (center_coords[0] + cam_half_w, center_coords[1] + cam_half_h),
        (center_coords[0] - cam_half_w, center_coords[1] + cam_half_h)
    ]
    
    # Rotate rectangle by FOV tilt axis, then by difference
    total_rotation = - (ta_rotation_beam - ta_rotation_fov) + 90
    rotated_corners = []
    for px, py in rect_corners:
        rx, ry = rotate_point(px, py, center_coords[0], center_coords[1], total_rotation)
        rotated_corners.append([rx, ry])
    
    # Draw camera outline
    dpg.draw_polyline(rotated_corners, closed=True, color=fov_color, thickness=thickness, parent=draw_list)

def makeIconRotation(ccw=False):
    """Makes clockwise arrow icon."""

    if ccw:
        tag = "icon_ccw"
    else:
        tag = "icon_cw"

    if dpg.does_item_exist(tag):
        return tag

    img = np.zeros((13, 13))
    dims = img.shape[:2]

    radius = 5
    i, j, val = draw.circle_perimeter_aa(dims[0] // 2, dims[1] // 2, radius)
    img[i, j] = val

    img[5:10, 9:12] = 0
    img[4, 8:12] = 1
    img[1:4, 11] = 1

    if ccw:
        img = np.flip(img, axis=1)

    tex_img = np.ravel(np.dstack([np.ones(dims), np.ones(dims), np.ones(dims), img]))

    with dpg.texture_registry():
        dpg.add_static_texture(width=dims[1], height=dims[0], default_value=tex_img, tag=tag)

    return tag

def makeIconFlip(horizontal=False):
    """Makes double sided arrow icon."""

    if horizontal:
        tag = "icon_fliph"
    else:
        tag = "icon_flipv"

    if dpg.does_item_exist(tag):
        return tag

    img = np.zeros((13, 13))
    dims = img.shape[:2]

    i, j, val = draw.line_aa(1, dims[0] // 2, 3, dims[0] // 2 + 2)
    img[i, j] = val
    i, j, val = draw.line_aa(1, dims[0] // 2, 3, dims[0] // 2 - 2)
    img[i, j] = val

    i, j, val = draw.line_aa(dims[1] - 2, dims[0] // 2, dims[1] - 4, dims[0] // 2 + 2)
    img[i, j] = val
    i, j, val = draw.line_aa(dims[1] - 2, dims[0] // 2, dims[1] - 4, dims[0] // 2 - 2)
    img[i, j] = val

    i, j, val = draw.line_aa(1, dims[0] // 2, dims[1] - 2, dims[0] // 2)
    img[i, j] = val

    if horizontal:
        img = img.T

    tex_img = np.ravel(np.dstack([np.ones(dims), np.ones(dims), np.ones(dims), img]))

    with dpg.texture_registry():
        dpg.add_static_texture(width=dims[1], height=dims[0], default_value=tex_img, tag=tag)

    return tag

def makeIconDelete():
    """Makes trashcan icon."""

    tag = "icon_delete"

    if dpg.does_item_exist(tag):
        return tag

    img = np.zeros((13, 13))
    dims = img.shape[:2]
    radius = 2

    # Corners
    i, j, val = draw.circle_perimeter_aa(9, 4, radius)
    img[i, j] = val
    i, j, val = draw.circle_perimeter_aa(9, 8, radius)
    img[i, j] = val
    # Clean center
    img[0:10, 3:10] = 0
    img[0:12, 5:8] = 0
    # Bottom
    i, j, val = draw.line_aa(11, 4, 11, 8)
    img[i, j] = val
    # Sides
    i, j, val = draw.line_aa(4, 2, 9, 2)
    img[i, j] = val
    i, j, val = draw.line_aa(5, 4, 9, 4)
    img[i, j] = val
    i, j, val = draw.line_aa(5, 6, 9, 6)
    img[i, j] = val
    i, j, val = draw.line_aa(5, 8, 9, 8)
    img[i, j] = val
    i, j, val = draw.line_aa(4, 10, 9, 10)
    img[i, j] = val
    # Top

    i, j, val = draw.line_aa(3, 3, 1, 5)
    img[i, j] = val
    i, j, val = draw.line_aa(1, 7, 3, 9)
    img[i, j] = val
    i, j, val = draw.line_aa(3, 1, 3, 11)
    img[i, j] = val
    img[1, 6] = 1

    tex_img = np.ravel(np.dstack([np.ones(dims), np.ones(dims), np.ones(dims), img]))

    with dpg.texture_registry():
        dpg.add_static_texture(width=dims[1], height=dims[0], default_value=tex_img, tag=tag)

    return tag

def makeIconEdit():
    """Makes pencil icon."""

    tag = "icon_edit"

    if dpg.does_item_exist(tag):
        return tag
    img = np.zeros((13, 13))
    dims = img.shape[:2]

    # Pencil sides
    i, j, val = draw.line_aa(7, 3, 0, 10)
    img[i, j] = val
    i, j, val = draw.line_aa(9, 5, 2, 12)
    img[i, j] = val

    # Pencils top/bottom
    i, j, val = draw.line_aa(0, 10, 2, 12)
    img[i, j] = val
    i, j, val = draw.line_aa(7, 3, 9, 5)
    img[i, j] = val
    i, j, val = draw.line_aa(2, 8, 4, 10)
    img[i, j] = val

    # Pencil tip
    i, j, val = draw.line_aa(7, 3, 10, 2)
    img[i, j] += val
    i, j, val = draw.line_aa(9, 5, 10, 2)
    img[i, j] += val

    # Paper
    i, j, val = draw.line_aa(2, 0, 12, 0)
    img[i, j] = val
    i, j, val = draw.line_aa(2, 0, 2, 5)
    img[i, j] = val
    i, j, val = draw.line_aa(12, 0, 12, 8)
    img[i, j] = val
    i, j, val = draw.line_aa(9, 8, 12, 8)
    img[i, j] = val

    img = np.clip(img, 0, 1)

    tex_img = np.ravel(np.dstack([np.ones(dims), np.ones(dims), np.ones(dims), img]))

    with dpg.texture_registry():
        dpg.add_static_texture(width=dims[1], height=dims[0], default_value=tex_img, tag=tag)

    return tag

def makeIconSnapshot():
    """Makes camera icon."""

    tag = "icon_snapshot"

    if dpg.does_item_exist(tag):
        return tag
    img = np.zeros((13, 13))
    dims = img.shape[:2]

    radius = 3
    i, j, val = draw.circle_perimeter_aa(dims[0] // 2 + 1, dims[1] // 2, radius)
    img[i, j] = val

    # Flash
    i, j, val = draw.line_aa(3, 3, 1, 5)
    img[i, j] = val
    i, j, val = draw.line_aa(1, 5, 1, 7)
    img[i, j] = val
    i, j, val = draw.line_aa(1, 7, 3, 9)
    img[i, j] = val

    # Box
    i, j, val = draw.line_aa(3, 0, 11, 0)
    img[i, j] = val
    i, j, val = draw.line_aa(3, 0, 3, 12)
    img[i, j] = val
    i, j, val = draw.line_aa(11, 0, 11, 12)
    img[i, j] = val
    i, j, val = draw.line_aa(3, 12, 11, 12)
    img[i, j] = val

    img = np.clip(img, 0, 1)

    tex_img = np.ravel(np.dstack([np.ones(dims), np.ones(dims), np.ones(dims), img]))

    with dpg.texture_registry():
        dpg.add_static_texture(width=dims[1], height=dims[0], default_value=tex_img, tag=tag)

    return tag

def makeIconResetZoom():
    """Makes zoom reset icon."""

    tag = "icon_resetzoom"

    if dpg.does_item_exist(tag):
        return tag
    img = np.zeros((13, 13))
    dims = img.shape[:2]

    # Top left
    i, j, val = draw.line_aa(1, 1, 4, 4)
    img[i, j] = val
    i, j, val = draw.line_aa(0, 0, 0, 3)
    img[i, j] = val
    i, j, val = draw.line_aa(0, 0, 3, 0)
    img[i, j] = val

    # Top right
    i, j, val = draw.line_aa(4, 8, 1, 11)
    img[i, j] = val
    i, j, val = draw.line_aa(0, 12, 3, 12)
    img[i, j] = val
    i, j, val = draw.line_aa(0, 12, 0, 9)
    img[i, j] = val

    # Bottom right
    i, j, val = draw.line_aa(8, 8, 11, 11)
    img[i, j] = val
    i, j, val = draw.line_aa(12, 12, 9, 12)
    img[i, j] = val
    i, j, val = draw.line_aa(12, 12, 12, 9)
    img[i, j] = val

    # Bottom left
    i, j, val = draw.line_aa(8, 4, 11, 1)
    img[i, j] = val
    i, j, val = draw.line_aa(12, 0, 9, 0)
    img[i, j] = val
    i, j, val = draw.line_aa(12, 0, 12, 3)
    img[i, j] = val

    img = np.clip(img, 0, 1)

    tex_img = np.ravel(np.dstack([np.ones(dims), np.ones(dims), np.ones(dims), img]))

    with dpg.texture_registry():
        dpg.add_static_texture(width=dims[1], height=dims[0], default_value=tex_img, tag=tag)

    return tag

def makeIconShift():
    """Makes shift icon."""

    tag = "icon_shift"

    if dpg.does_item_exist(tag):
        return tag
    img = np.zeros((13, 13))
    dims = img.shape[:2]

    # Top down
    i, j, val = draw.line_aa(0, 6, 2, 8)
    img[i, j] = val
    i, j, val = draw.line_aa(0, 6, 2, 4)
    img[i, j] = val
    i, j, val = draw.line_aa(12, 6, 10, 8)
    img[i, j] = val
    i, j, val = draw.line_aa(12, 6, 10, 4)
    img[i, j] = val
    i, j, val = draw.line_aa(0, 6, 12, 6)
    img[i, j] = val

    # Left Right
    i, j, val = draw.line_aa(6, 0, 8, 2)
    img[i, j] = val
    i, j, val = draw.line_aa(6, 0, 4, 2)
    img[i, j] = val
    i, j, val = draw.line_aa(6, 12, 8, 10)
    img[i, j] = val
    i, j, val = draw.line_aa(6, 12, 4, 10)
    img[i, j] = val
    i, j, val = draw.line_aa(6, 0, 6, 12)
    img[i, j] = val

    # Center
    img[5:8, 5:8] = 0

    img = np.clip(img, 0, 1)

    tex_img = np.ravel(np.dstack([np.ones(dims), np.ones(dims), np.ones(dims), img]))

    with dpg.texture_registry():
        dpg.add_static_texture(width=dims[1], height=dims[0], default_value=tex_img, tag=tag)

    return tag

def makeIconShiftLR():
    """Makes shift icon."""

    tag = "icon_shift_lr"

    if dpg.does_item_exist(tag):
        return tag
    img = np.zeros((13, 13))
    dims = img.shape[:2]

    # Left Right
    i, j, val = draw.line_aa(6, 0, 8, 2)
    img[i, j] = val
    i, j, val = draw.line_aa(6, 0, 4, 2)
    img[i, j] = val
    i, j, val = draw.line_aa(6, 12, 8, 10)
    img[i, j] = val
    i, j, val = draw.line_aa(6, 12, 4, 10)
    img[i, j] = val
    i, j, val = draw.line_aa(6, 0, 6, 12)
    img[i, j] = val

    # Center
    img[5:8, 5:8] = 0

    tex_img = np.ravel(np.dstack([np.ones(dims), np.ones(dims), np.ones(dims), img]))

    with dpg.texture_registry():
        dpg.add_static_texture(width=dims[1], height=dims[0], default_value=tex_img, tag=tag)

    return tag

def makeIconShiftUD():
    """Makes shift icon."""

    tag = "icon_shift_ud"

    if dpg.does_item_exist(tag):
        return tag
    img = np.zeros((13, 13))
    dims = img.shape[:2]

    # Top down
    i, j, val = draw.line_aa(0, 6, 2, 8)
    img[i, j] = val
    i, j, val = draw.line_aa(0, 6, 2, 4)
    img[i, j] = val
    i, j, val = draw.line_aa(12, 6, 10, 8)
    img[i, j] = val
    i, j, val = draw.line_aa(12, 6, 10, 4)
    img[i, j] = val
    i, j, val = draw.line_aa(0, 6, 12, 6)
    img[i, j] = val

    # Center
    img[5:8, 5:8] = 0

    tex_img = np.ravel(np.dstack([np.ones(dims), np.ones(dims), np.ones(dims), img]))

    with dpg.texture_registry():
        dpg.add_static_texture(width=dims[1], height=dims[0], default_value=tex_img, tag=tag)

    return tag

def makeIconShiftULDR():
    """Makes shift icon."""

    tag = "icon_shift_uldr"

    if dpg.does_item_exist(tag):
        return tag
    img = np.zeros((13, 13))
    dims = img.shape[:2]

    # Top left
    i, j, val = draw.line_aa(1, 1, 4, 4)
    img[i, j] = val
    i, j, val = draw.line_aa(0, 0, 0, 3)
    img[i, j] = val
    i, j, val = draw.line_aa(0, 0, 3, 0)
    img[i, j] = val

    # Bottom right
    i, j, val = draw.line_aa(8, 8, 11, 11)
    img[i, j] = val
    i, j, val = draw.line_aa(12, 12, 9, 12)
    img[i, j] = val
    i, j, val = draw.line_aa(12, 12, 12, 9)
    img[i, j] = val

    tex_img = np.ravel(np.dstack([np.ones(dims), np.ones(dims), np.ones(dims), img]))

    with dpg.texture_registry():
        dpg.add_static_texture(width=dims[1], height=dims[0], default_value=tex_img, tag=tag)

    return tag

def makeIconShiftURDL():
    """Makes shift icon."""

    tag = "icon_shift_urdl"

    if dpg.does_item_exist(tag):
        return tag
    img = np.zeros((13, 13))
    dims = img.shape[:2]

    # Top right
    i, j, val = draw.line_aa(4, 8, 1, 11)
    img[i, j] = val
    i, j, val = draw.line_aa(0, 12, 3, 12)
    img[i, j] = val
    i, j, val = draw.line_aa(0, 12, 0, 9)
    img[i, j] = val

    # Bottom left
    i, j, val = draw.line_aa(8, 4, 11, 1)
    img[i, j] = val
    i, j, val = draw.line_aa(12, 0, 9, 0)
    img[i, j] = val
    i, j, val = draw.line_aa(12, 0, 12, 3)
    img[i, j] = val

    tex_img = np.ravel(np.dstack([np.ones(dims), np.ones(dims), np.ones(dims), img]))

    with dpg.texture_registry():
        dpg.add_static_texture(width=dims[1], height=dims[0], default_value=tex_img, tag=tag)

    return tag

def makeIconGrid():
    """Makes grid icon."""

    tag = "icon_grid"

    if dpg.does_item_exist(tag):
        return tag
    img = np.zeros((13, 13))
    dims = img.shape[:2]

    img[:, [2, 6, 10]] = 1
    img[[2, 6, 10], :] = 1

    tex_img = np.ravel(np.dstack([np.ones(dims), np.ones(dims), np.ones(dims), img]))

    with dpg.texture_registry():
        dpg.add_static_texture(width=dims[1], height=dims[0], default_value=tex_img, tag=tag)

    return tag

def makeIconHoles():
    """Makes holes icon."""

    tag = "icon_holes"

    if dpg.does_item_exist(tag):
        return tag
    img = np.zeros((13, 13))
    dims = img.shape[:2]

    top_left = [[0, 0], [0, 5], [0, 10], [5, 0], [5, 5], [5, 10], [10, 0], [10, 5], [10, 10]]

    for x, y in top_left:
        img[np.array([1, 0, 2, 1]) + x, np.array([0, 1, 1, 2]) + y] = 1
        img[np.array([0, 2, 0, 2]) + x, np.array([0, 0, 2, 2]) + y] = 0.5

    tex_img = np.ravel(np.dstack([np.ones(dims), np.ones(dims), np.ones(dims), img]))

    with dpg.texture_registry():
        dpg.add_static_texture(width=dims[1], height=dims[0], default_value=tex_img, tag=tag)

    return tag

def makeIconDense():
    """Makes dense pattern icon."""

    tag = "icon_dense"

    if dpg.does_item_exist(tag):
        return tag
    img = np.zeros((13, 13))
    dims = img.shape[:2]

    top_left = [[3, 1], [1, 5], [3, 9], [7, 1], [5, 5], [9, 5], [7, 9]]

    for x, y in top_left:
        img[np.array([1, 0, 2, 1]) + x, np.array([0, 1, 1, 2]) + y] = 1
        img[np.array([0, 2, 0, 2]) + x, np.array([0, 0, 2, 2]) + y] = 0.5

    tex_img = np.ravel(np.dstack([np.ones(dims), np.ones(dims), np.ones(dims), img]))

    with dpg.texture_registry():
        dpg.add_static_texture(width=dims[1], height=dims[0], default_value=tex_img, tag=tag)

    return tag

def makeIconPolygon():
    """Makes polygon icon."""

    tag = "icon_polygon"

    if dpg.does_item_exist(tag):
        return tag
    img = np.zeros((13, 13))
    dims = img.shape[:2]

    i, j, val = draw.line_aa(0, 6, 5, 0)
    img[i, j] = val

    i, j, val = draw.line_aa(0, 6, 5, 12)
    img[i, j] = val

    i, j, val = draw.line_aa(12, 3, 5, 0)
    img[i, j] = val

    i, j, val = draw.line_aa(12, 9, 5, 12)
    img[i, j] = val

    i, j, val = draw.line_aa(12, 3, 12, 9)
    img[i, j] = val

    tex_img = np.ravel(np.dstack([np.ones(dims), np.ones(dims), np.ones(dims), img]))

    with dpg.texture_registry():
        dpg.add_static_texture(width=dims[1], height=dims[0], default_value=tex_img, tag=tag)

    return tag

def makeIconSave():
    """Makes save icon."""

    tag = "icon_save"

    if dpg.does_item_exist(tag):
        return tag
    img = np.zeros((13, 13))
    dims = img.shape[:2]

    # Left
    i, j, val = draw.line_aa(1, 1, 11, 1)
    img[i, j] = val

    # Right
    i, j, val = draw.line_aa(5, 11, 11, 11)
    img[i, j] = val

    # Bottom
    i, j, val = draw.line_aa(11, 1, 11, 11)
    img[i, j] = val

    # Top
    i, j, val = draw.line_aa(1, 1, 1, 8)
    img[i, j] = val

    # Corner
    i, j, val = draw.line_aa(4, 11, 1, 8)
    img[i, j] = val

    # Bottom rect
    i, j, val = draw.line_aa(7, 3, 11, 3)
    img[i, j] = val
    i, j, val = draw.line_aa(7, 9, 11, 9)
    img[i, j] = val
    i, j, val = draw.line_aa(7, 3, 7, 9)
    img[i, j] = val

    # Top rect
    i, j, val = draw.line_aa(2, 3, 4, 3)
    img[i, j] = val
    i, j, val = draw.line_aa(2, 8, 4, 8)
    img[i, j] = val
    i, j, val = draw.line_aa(2, 7, 4, 7)
    img[i, j] = val

    i, j, val = draw.line_aa(4, 4, 4, 8)
    img[i, j] = val

    tex_img = np.ravel(np.dstack([np.ones(dims), np.ones(dims), np.ones(dims), img]))

    with dpg.texture_registry():
        dpg.add_static_texture(width=dims[1], height=dims[0], default_value=tex_img, tag=tag)

    return tag

def makeIconFromImg(image_name, color=None):
    """Makes folder icon."""
    tag = f"icon_{image_name}_{color}"

    if dpg.does_item_exist(tag):
        return tag

    width, height, channels, data = dpg.load_image(str(IMG_DIR / f"{image_name}.png"))
    
    # Change color
    if color:
        # Convert the data (a flat list) to numpy array for easy manipulation
        img = np.frombuffer(data, dtype=np.float32)  # DPG uses float32 in range 0–1
        img = img.reshape((height, width, 4))

        # Define a tint color (R,G,B,A) — values 0–1
        tint = np.array([int(color[1:3], 16) / 255, 
                         int(color[3:5], 16) / 255, 
                         int(color[5:7], 16) / 255, 1.0])

        # Multiply RGB channels by the tint
        img[..., :3] *= tint[:3]

        # Convert back to a flat list
        data = img.flatten().tolist()

    with dpg.texture_registry():
        dpg.add_static_texture(width=width, height=height, default_value=data, tag=tag)

    return tag

def makeIco():
    """Makes icon for ICO file."""

    logo_center = np.array([[0, 0, 0, 0, 0, 0, 0, 0, 125, 170, 209, 209, 209, 209, 209, 209, 209, 209, 209, 209, 209, 209, 209, 209, 209, 209, 66, 0, 0, 0, 0, 156, 209, 209, 209, 209, 209, 209, 209, 209, 209, 209, 209, 209, 209, 209, 197, 156, 66, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 38, 141, 184, 233, 255, 141, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 88, 156, 197, 209, 209, 209, 209, 209, 209, 209, 209, 209, 209, 209, 209, 209, 209, 141, 0, 0, 209, 209, 209, 209, 209, 209, 209, 209, 209, 209, 209, 209, 209, 209, 209, 209, 209, 209, 209, 209, 209, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 125, 233, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 233, 0, 0, 0, 0, 0, 233, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 197, 38, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 141, 255, 255, 255, 255, 255, 233, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 88, 209, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 107, 0, 0, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 209, 0, 0, 0, 0], [0, 0, 0, 0, 0, 156, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 170, 0, 0, 0, 0, 88, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 244, 88, 0, 0, 0, 0, 0, 0, 0, 0, 0, 233, 255, 255, 255, 255, 255, 255, 141, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 107, 244, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 244, 0, 0, 0, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 156, 0, 0, 0, 0], [0, 0, 0, 0, 125, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 125, 0, 0, 0, 0, 156, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 221, 0, 0, 0, 0, 0, 0, 0, 0, 141, 255, 255, 255, 255, 255, 255, 255, 209, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 88, 244, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 184, 0, 0, 0, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 66, 0, 0, 0, 0], [0, 0, 0, 0, 233, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 244, 0, 0, 0, 0, 0, 221, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 156, 0, 0, 0, 0, 0, 0, 0, 233, 255, 255, 255, 255, 255, 255, 255, 255, 107, 0, 0, 0, 0, 0, 0, 0, 0, 0, 221, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 141, 0, 0, 0, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 233, 0, 0, 0, 0, 0], [0, 0, 0, 88, 255, 255, 255, 255, 255, 221, 38, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 88, 244, 255, 255, 255, 255, 233, 0, 0, 0, 0, 0, 0, 141, 255, 255, 255, 255, 255, 255, 255, 255, 255, 209, 0, 0, 0, 0, 0, 0, 0, 0, 141, 255, 255, 255, 255, 255, 244, 156, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 255, 255, 255, 255, 107, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 107, 255, 255, 255, 255, 255, 107, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 66, 38, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 141, 255, 255, 255, 255, 255, 66, 0, 0, 0, 0, 0, 233, 255, 255, 255, 255, 107, 255, 255, 255, 255, 255, 107, 0, 0, 0, 0, 0, 0, 0, 221, 255, 255, 255, 255, 255, 125, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 255, 255, 255, 255, 107, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 107, 255, 255, 255, 255, 255, 125, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 38, 125, 170, 221, 255, 107, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 107, 255, 255, 255, 255, 255, 107, 0, 0, 0, 0, 141, 255, 255, 255, 255, 184, 0, 184, 255, 255, 255, 255, 209, 0, 0, 0, 0, 0, 0, 66, 255, 255, 255, 255, 255, 209, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 255, 255, 255, 255, 107, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 38, 255, 255, 255, 255, 255, 244, 125, 107, 107, 107, 107, 107, 107, 107, 107, 107, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 255, 255, 255, 255, 107, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 125, 255, 255, 255, 255, 255, 107, 0, 0, 0, 0, 233, 255, 255, 255, 255, 66, 0, 66, 255, 255, 255, 255, 255, 107, 0, 0, 0, 0, 0, 107, 255, 255, 255, 255, 255, 141, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 255, 255, 255, 255, 156, 107, 107, 107, 107, 107, 107, 107, 107, 107, 107, 107, 107, 88, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 209, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 233, 170, 66, 0, 0, 0, 0, 0, 0, 255, 255, 255, 255, 255, 107, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 209, 255, 255, 255, 255, 255, 38, 0, 0, 0, 141, 255, 255, 255, 255, 209, 0, 0, 0, 197, 255, 255, 255, 255, 184, 0, 0, 0, 0, 0, 156, 255, 255, 255, 255, 255, 66, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 209, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 88, 244, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 244, 141, 0, 0, 0, 0, 0, 255, 255, 255, 255, 255, 184, 156, 156, 156, 156, 156, 156, 156, 156, 156, 156, 209, 255, 255, 255, 255, 255, 221, 0, 0, 0, 0, 233, 255, 255, 255, 255, 107, 0, 0, 0, 107, 255, 255, 255, 255, 255, 66, 0, 0, 0, 0, 156, 255, 255, 255, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 209, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 88, 244, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 141, 0, 0, 0, 0, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 125, 0, 0, 0, 141, 255, 255, 255, 255, 209, 0, 0, 0, 0, 0, 209, 255, 255, 255, 255, 184, 0, 0, 0, 0, 156, 255, 255, 255, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 209, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 66, 184, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 244, 38, 0, 0, 0, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 184, 0, 0, 0, 0, 233, 255, 255, 255, 255, 141, 0, 0, 0, 0, 0, 107, 255, 255, 255, 255, 255, 66, 0, 0, 0, 156, 255, 255, 255, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 209, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 38, 107, 156, 156, 156, 156, 156, 156, 156, 156, 156, 156, 233, 255, 255, 255, 255, 255, 156, 0, 0, 0, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 170, 0, 0, 0, 0, 141, 255, 255, 255, 255, 233, 0, 0, 0, 0, 0, 0, 0, 221, 255, 255, 255, 255, 184, 0, 0, 0, 107, 255, 255, 255, 255, 255, 88, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 255, 255, 255, 255, 184, 156, 156, 156, 156, 156, 156, 156, 156, 156, 156, 156, 156, 141, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 38, 233, 255, 255, 255, 255, 197, 0, 0, 0, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 233, 184, 66, 0, 0, 0, 0, 0, 233, 255, 255, 255, 255, 141, 0, 66, 107, 107, 107, 107, 107, 170, 255, 255, 255, 255, 255, 66, 0, 0, 38, 255, 255, 255, 255, 255, 156, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 255, 255, 255, 255, 107, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 209, 255, 255, 255, 255, 209, 0, 0, 0, 255, 255, 255, 255, 255, 156, 107, 107, 107, 107, 107, 107, 107, 107, 107, 66, 0, 0, 0, 0, 0, 0, 0, 0, 125, 255, 255, 255, 255, 233, 0, 0, 197, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 170, 0, 0, 0, 221, 255, 255, 255, 255, 244, 38, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 255, 255, 255, 255, 107, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 38, 244, 255, 255, 255, 255, 197, 0, 0, 0, 255, 255, 255, 255, 255, 107, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 209, 255, 255, 255, 255, 156, 0, 66, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 244, 38, 0, 0, 141, 255, 255, 255, 255, 255, 221, 66, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 255, 255, 255, 255, 107, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 156, 156, 156, 156, 156, 156, 156, 156, 156, 156, 156, 156, 156, 156, 197, 244, 255, 255, 255, 255, 255, 156, 0, 0, 0, 255, 255, 255, 255, 255, 107, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 107, 255, 255, 255, 255, 244, 38, 0, 170, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 156, 0, 0, 0, 221, 255, 255, 255, 255, 255, 255, 209, 170, 156, 156, 156, 156, 156, 156, 156, 156, 156, 156, 156, 156, 107, 0, 0, 255, 255, 255, 255, 255, 184, 156, 156, 156, 156, 156, 156, 156, 156, 156, 156, 156, 156, 156, 156, 156, 0, 0, 0, 0], [0, 0, 0, 0, 107, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 244, 38, 0, 0, 0, 255, 255, 255, 255, 255, 107, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 209, 255, 255, 255, 255, 156, 0, 38, 244, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 244, 38, 0, 0, 88, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 125, 0, 0, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 221, 0, 0, 0, 0], [0, 0, 0, 0, 170, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 125, 0, 0, 0, 0, 255, 255, 255, 255, 255, 107, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 107, 255, 255, 255, 255, 255, 66, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 38, 244, 255, 255, 255, 255, 156, 0, 0, 0, 141, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 244, 0, 0, 0, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 156, 0, 0, 0, 0], [0, 0, 0, 0, 233, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 233, 107, 0, 0, 0, 0, 0, 255, 255, 255, 255, 255, 107, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 209, 255, 255, 255, 255, 184, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 156, 255, 255, 255, 255, 244, 38, 0, 0, 0, 125, 244, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 197, 0, 0, 0, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 88, 0, 0, 0, 0], [0, 0, 0, 66, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 244, 209, 141, 38, 0, 0, 0, 0, 0, 0, 255, 255, 255, 255, 255, 107, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 107, 255, 255, 255, 255, 255, 66, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 38, 244, 255, 255, 255, 255, 156, 0, 0, 0, 0, 38, 156, 209, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 141, 0, 0, 0, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 233, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 66, 107, 107, 107, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 38, 38, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 66, 107, 107, 107, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 88, 209, 209, 209, 209, 209, 209, 209, 209, 209, 209, 209, 209, 209, 209, 209, 209, 209, 209, 209, 209, 209, 209, 141, 0, 0, 0, 0, 0, 0, 0, 107, 170, 221, 255, 255, 255, 255, 255, 255, 255, 209, 156, 66, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 107, 170, 221, 255, 209, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 66, 209, 209, 209, 209, 209, 88, 0, 0, 0, 0, 0, 0, 0, 0, 107, 170, 221, 255, 255, 255, 255, 255, 255, 255, 209, 156, 66, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 107, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 88, 0, 0, 0, 0, 0, 107, 233, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 209, 88, 0, 0, 0, 0, 0, 0, 0, 255, 255, 255, 255, 255, 255, 107, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 209, 255, 255, 255, 255, 255, 107, 0, 0, 0, 0, 0, 0, 107, 233, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 209, 88, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 107, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 233, 0, 0, 0, 0, 0, 184, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 156, 0, 0, 0, 0, 0, 0, 255, 255, 255, 255, 255, 255, 209, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 107, 255, 255, 255, 255, 255, 255, 107, 0, 0, 0, 0, 0, 184, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 156, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 107, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 184, 0, 0, 0, 0, 221, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 170, 0, 0, 0, 0, 0, 255, 255, 255, 255, 255, 255, 255, 141, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 233, 255, 255, 255, 255, 255, 255, 107, 0, 0, 0, 0, 221, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 170, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 107, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 125, 0, 0, 0, 170, 255, 255, 255, 255, 255, 255, 255, 221, 184, 156, 156, 156, 184, 221, 255, 255, 255, 255, 255, 255, 255, 125, 0, 0, 0, 0, 255, 255, 255, 255, 255, 255, 255, 233, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 141, 255, 255, 255, 255, 255, 255, 255, 107, 0, 0, 0, 170, 255, 255, 255, 255, 255, 255, 255, 221, 184, 156, 156, 156, 184, 221, 255, 255, 255, 255, 255, 255, 255, 125, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 107, 255, 255, 255, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 107, 255, 255, 255, 255, 255, 255, 184, 66, 0, 0, 0, 0, 0, 0, 0, 66, 209, 255, 255, 255, 255, 255, 244, 38, 0, 0, 0, 255, 255, 255, 255, 255, 255, 255, 255, 156, 0, 0, 0, 0, 0, 0, 0, 0, 0, 38, 244, 255, 255, 255, 255, 255, 255, 255, 107, 0, 0, 107, 255, 255, 255, 255, 255, 255, 184, 66, 0, 0, 0, 0, 0, 0, 0, 66, 209, 255, 255, 255, 255, 255, 244, 38, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 107, 255, 255, 255, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 197, 255, 255, 255, 255, 255, 141, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 184, 255, 255, 255, 255, 255, 156, 0, 0, 0, 255, 255, 255, 255, 255, 255, 255, 255, 244, 38, 0, 0, 0, 0, 0, 0, 0, 0, 156, 255, 255, 255, 255, 255, 255, 255, 255, 107, 0, 0, 197, 255, 255, 255, 255, 255, 141, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 184, 255, 255, 255, 255, 255, 156, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 107, 255, 255, 255, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 38, 255, 255, 255, 255, 255, 197, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 38, 233, 255, 255, 255, 255, 221, 0, 0, 0, 255, 255, 255, 255, 255, 255, 255, 255, 255, 156, 0, 0, 0, 0, 0, 0, 0, 66, 244, 255, 255, 255, 255, 255, 255, 255, 255, 107, 0, 38, 255, 255, 255, 255, 255, 197, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 38, 233, 255, 255, 255, 255, 221, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 107, 255, 255, 255, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 107, 255, 255, 255, 255, 255, 125, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 170, 255, 255, 255, 255, 255, 38, 0, 0, 255, 255, 255, 255, 255, 255, 255, 255, 255, 244, 66, 0, 0, 0, 0, 0, 0, 184, 255, 255, 255, 255, 255, 255, 255, 255, 255, 107, 0, 107, 255, 255, 255, 255, 255, 125, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 170, 255, 255, 255, 255, 255, 38, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 107, 255, 255, 255, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 156, 255, 255, 255, 255, 255, 38, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 107, 255, 255, 255, 255, 255, 107, 0, 0, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 184, 0, 0, 0, 0, 0, 107, 255, 255, 255, 255, 244, 255, 255, 255, 255, 255, 107, 0, 156, 255, 255, 255, 255, 255, 38, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 107, 255, 255, 255, 255, 255, 107, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 107, 255, 255, 255, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 156, 255, 255, 255, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 107, 255, 255, 255, 255, 255, 107, 0, 0, 255, 255, 255, 255, 255, 197, 255, 255, 255, 255, 255, 66, 0, 0, 0, 0, 209, 255, 255, 255, 255, 156, 255, 255, 255, 255, 255, 107, 0, 156, 255, 255, 255, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 107, 255, 255, 255, 255, 255, 107, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 107, 255, 255, 255, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 156, 255, 255, 255, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 107, 255, 255, 255, 255, 255, 107, 0, 0, 255, 255, 255, 255, 255, 107, 233, 255, 255, 255, 255, 209, 0, 0, 0, 125, 255, 255, 255, 255, 233, 0, 255, 255, 255, 255, 255, 107, 0, 156, 255, 255, 255, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 107, 255, 255, 255, 255, 255, 107, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 107, 255, 255, 255, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 156, 255, 255, 255, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 107, 255, 255, 255, 255, 255, 107, 0, 0, 255, 255, 255, 255, 255, 107, 107, 255, 255, 255, 255, 255, 107, 0, 0, 233, 255, 255, 255, 255, 107, 0, 255, 255, 255, 255, 255, 107, 0, 156, 255, 255, 255, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 107, 255, 255, 255, 255, 255, 107, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 107, 255, 255, 255, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 125, 255, 255, 255, 255, 255, 107, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 156, 255, 255, 255, 255, 255, 66, 0, 0, 255, 255, 255, 255, 255, 107, 0, 197, 255, 255, 255, 255, 209, 0, 156, 255, 255, 255, 255, 209, 0, 0, 255, 255, 255, 255, 255, 107, 0, 125, 255, 255, 255, 255, 255, 107, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 156, 255, 255, 255, 255, 255, 66, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 107, 255, 255, 255, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 66, 255, 255, 255, 255, 255, 184, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 209, 255, 255, 255, 255, 244, 0, 0, 0, 255, 255, 255, 255, 255, 107, 0, 66, 244, 255, 255, 255, 255, 156, 244, 255, 255, 255, 255, 88, 0, 0, 255, 255, 255, 255, 255, 107, 0, 66, 255, 255, 255, 255, 255, 184, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 209, 255, 255, 255, 255, 244, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 107, 255, 255, 255, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 221, 255, 255, 255, 255, 255, 88, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 141, 255, 255, 255, 255, 255, 184, 0, 0, 0, 255, 255, 255, 255, 255, 107, 0, 0, 156, 255, 255, 255, 255, 255, 255, 255, 255, 255, 184, 0, 0, 0, 255, 255, 255, 255, 255, 107, 0, 0, 221, 255, 255, 255, 255, 255, 88, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 141, 255, 255, 255, 255, 255, 184, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 107, 255, 255, 255, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 141, 255, 255, 255, 255, 255, 244, 107, 0, 0, 0, 0, 0, 0, 0, 0, 0, 156, 255, 255, 255, 255, 255, 255, 66, 0, 0, 0, 255, 255, 255, 255, 255, 107, 0, 0, 38, 233, 255, 255, 255, 255, 255, 255, 255, 244, 38, 0, 0, 0, 255, 255, 255, 255, 255, 107, 0, 0, 141, 255, 255, 255, 255, 255, 244, 107, 0, 0, 0, 0, 0, 0, 0, 0, 0, 156, 255, 255, 255, 255, 255, 255, 66, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 107, 255, 255, 255, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 209, 255, 255, 255, 255, 255, 255, 221, 156, 125, 107, 107, 107, 141, 170, 233, 255, 255, 255, 255, 255, 255, 170, 0, 0, 0, 0, 255, 255, 255, 255, 255, 107, 0, 0, 0, 125, 255, 255, 255, 255, 255, 255, 255, 156, 0, 0, 0, 0, 255, 255, 255, 255, 255, 107, 0, 0, 0, 209, 255, 255, 255, 255, 255, 255, 221, 156, 125, 107, 107, 107, 141, 170, 233, 255, 255, 255, 255, 255, 255, 170, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 107, 255, 255, 255, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 38, 233, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 221, 38, 0, 0, 0, 0, 255, 255, 255, 255, 255, 107, 0, 0, 0, 0, 209, 255, 255, 255, 255, 255, 233, 38, 0, 0, 0, 0, 255, 255, 255, 255, 255, 107, 0, 0, 0, 38, 233, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 221, 38, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 107, 255, 255, 255, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 66, 221, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 197, 38, 0, 0, 0, 0, 0, 255, 255, 255, 255, 255, 107, 0, 0, 0, 0, 88, 255, 255, 255, 255, 255, 141, 0, 0, 0, 0, 0, 255, 255, 255, 255, 255, 107, 0, 0, 0, 0, 66, 221, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 197, 38, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 107, 255, 255, 255, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 38, 170, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 244, 156, 0, 0, 0, 0, 0, 0, 0, 255, 255, 255, 255, 255, 107, 0, 0, 0, 0, 0, 170, 255, 255, 255, 221, 0, 0, 0, 0, 0, 0, 255, 255, 255, 255, 255, 107, 0, 0, 0, 0, 0, 38, 170, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 244, 156, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 107, 255, 255, 255, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 66, 170, 233, 255, 255, 255, 255, 255, 255, 255, 255, 255, 209, 141, 38, 0, 0, 0, 0, 0, 0, 0, 0, 255, 255, 255, 255, 255, 107, 0, 0, 0, 0, 0, 38, 107, 107, 107, 66, 0, 0, 0, 0, 0, 0, 255, 255, 255, 255, 255, 107, 0, 0, 0, 0, 0, 0, 0, 66, 170, 233, 255, 255, 255, 255, 255, 255, 255, 255, 255, 209, 141, 38, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 66, 107, 156, 156, 156, 156, 125, 107, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 66, 107, 156, 156, 156, 156, 125, 107, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]])
    logo = np.zeros((128, 128), dtype=np.uint8)
    start_x, start_y = (np.array(logo.shape) - np.array(logo_center.shape)) // 2
    logo[start_x: start_x + logo_center.shape[0], start_y: start_y + logo_center.shape[1]] = logo_center

    if not Path(__file__).parent.joinpath("logo.ico").exists():
        # Default standard icon sizes
        ico_sizes = [
            (16, 16),   # System tray, taskbar
            (32, 32),   # Default desktop icon
            (48, 48),   # Larger desktop icon
            (64, 64),   # High DPI
            (128, 128), # Modern high-res
        ]
        img = Image.fromarray(logo)
        img.save(Path(__file__).parent.joinpath("logo.ico"), sizes=ico_sizes)

    return logo_center

def window_size_change(logo_dims, align="left"):

    if align == "left":
        # Update items anchored to side of window
        dpg.set_item_pos("logo_img", pos=(10, dpg.get_viewport_client_height() - 40 - logo_dims[0]))
        #dpg.set_item_pos("logo_text", pos=(10 + logo_dims[1] / 2 - (30), dpg.get_viewport_client_height() - 40 - logo_dims[0] / 2))
        dpg.set_item_pos("version_text", pos=(10 + logo_dims[1] / 2 - (30), dpg.get_viewport_client_height() + 5 - logo_dims[0] / 2))
    elif align == "right":
        # Update items anchored to side of window
        dpg.set_item_pos("logo_img", pos=(dpg.get_viewport_client_width() - 10 - logo_dims[1], dpg.get_viewport_client_height() - 40 - logo_dims[0]))
        #dpg.set_item_pos("logo_text", pos=(dpg.get_viewport_client_width() - 10 - logo_dims[1] / 2 - (30), dpg.get_viewport_client_height() - 40 - logo_dims[0] / 2))
        dpg.set_item_pos("version_text", pos=(dpg.get_viewport_client_width() - 10 - logo_dims[1] / 2 - (30), dpg.get_viewport_client_height() + 5 - logo_dims[0] / 2))

def askForSave():
    # TODO check for saving conditions
    dpg.stop_dearpygui()

_file_dialogs = []      # Tags of file dialogs (no shortcuts while one is open)

def fileNav(tag, callback, dir=False, extensions=[], default_path=""):
    if tag not in _file_dialogs:
        _file_dialogs.append(tag)
    with dpg.file_dialog(directory_selector=dir, default_path=default_path, show=False, callback=callback, tag=tag, cancel_callback=cancel_callback, width=700 ,height=400): 
        dpg.add_file_extension(".*") 
        for ext in extensions:
            dpg.add_file_extension(ext, color=COLORS["heading"])
