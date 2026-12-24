"""Render an ODF glyph tile with FURY master (fury.actor.sph_glyph, pygfx/wgpu, offscreen).

Input: m16_fury_prep.py npz (glyph radii on a dense sphere, FORCE FA, brain mask, SH order).
The radii are fitted in FURY's own real SH basis (fury.utils.create_sh_basis_matrix, 'standard'), which
the sph_glyph compute shader evaluates on its sphere; colour = |direction| ('orientation'), red L-R,
green A-P, blue S-I. Background: FORCE FA in grey, one unlit quad per brain voxel behind the glyphs.
Orthographic camera along +y (coronal), up +z, image right = +i (voxel frame LAS: subject left).
Usage: m17_fury_glyphs.py IN_NPZ OUT_PNG [SIZE_PX]
"""
import os
import sys

import numpy as np
import pygfx as gfx
from fury import actor, window
from fury.geometry import buffer_to_geometry
from fury.utils import create_sh_basis_matrix
from PIL import Image

src, out = sys.argv[1], sys.argv[2]
px = int(sys.argv[3]) if len(sys.argv) > 3 else 2880
z = np.load(src)
r, v, fa, mask, order = z["radii"], z["vertices"], z["fa"], z["mask"], int(z["order"])
nx, nz = mask.shape
# display size: GAIN multiplies every radius; no glyph extends beyond CAP voxels from its centre (input cap 0.47)
gain, cap = float(os.environ.get("GAIN", "1")), float(os.environ.get("CAP", "0.47"))
rmax = r.max(-1, keepdims=True)
r = r * np.minimum(gain, cap / np.maximum(rmax, 1e-9))

# fit the radii in FURY's basis (full real SH to order `order`; odd terms come out ~0)
B = create_sh_basis_matrix(v.astype(np.float64), order).astype(np.float64)
coef, *_ = np.linalg.lstsq(B, r.reshape(-1, len(v)).T, rcond=None)
fit = (B @ coef).T.reshape(r.shape)
err = np.abs(fit - r)[mask].max() / cap
print(f"SH order {order}: {coef.shape[0]} FURY coefficients; max |refit - radius| = {100 * err:.3f} % of full length")
coeffs = coef.T.reshape(nx, 1, nz, -1).astype(np.float32)

amb = float(os.environ.get("AMB", "0.6"))  # ambient light
dl = float(os.environ.get("DIRL", "3.0"))  # head light
scene = window.Scene(background=(1, 1, 1, 1), lights=[gfx.AmbientLight(intensity=amb)])
glyphs = actor.sph_glyph(coeffs, sphere=(96, 96), basis_type="standard", color_type="orientation",
                         shininess=30)
glyphs.material.specular = os.environ.get("SPEC", "#181818")
scene.add(glyphs)

# FA background: unlit grey quads at y = +1 (behind the glyphs as seen from -y)
qa, qb = np.nonzero(mask)
# display grey; pygfx treats vertex colours as linear and writes sRGB, and the output is decoded once
# with gamma 2.2 below, so these values and FURY's |direction| colours appear as given
g = np.clip(fa[qa, qb] / 0.8, 0, 1) * float(os.environ.get("BGR", "0.32")) + 0.04
corners = np.array([[-0.5, 0, -0.5], [0.5, 0, -0.5], [0.5, 0, 0.5], [-0.5, 0, 0.5]], np.float32)
QV = (corners[None] + np.c_[qa, np.full(qa.size, 1.0), qb][:, None]).reshape(-1, 3).astype(np.float32)
base = 4 * np.arange(qa.size)[:, None]
QF = np.concatenate([base + [0, 1, 2], base + [0, 2, 3]]).astype(np.int32)
QC = np.repeat(np.c_[g, g, g, np.ones_like(g)], 4, 0).astype(np.float32)
bg = gfx.Mesh(buffer_to_geometry(positions=QV, indices=QF, colors=QC),
              gfx.MeshBasicMaterial(color_mode="vertex", side="both"))
scene.add(bg)

cx, cz = (nx - 1) / 2, (nz - 1) / 2
cam = gfx.OrthographicCamera(nx, nz, maintain_aspect=True)
cam.add(gfx.DirectionalLight(intensity=dl))  # head light, moves with the camera
scene.add(cam)
sm = window.ShowManager(scene=scene, camera=cam, size=(px, int(px * nz / nx)), window_type="offscreen",
                        camera_light=True)
sm.screens[0].camera.local.position = (cx, -100.0, cz)
sm.screens[0].camera.world.reference_up = (0, 0, 1)
sm.screens[0].camera.look_at((cx, 0.0, cz))
c = sm.screens[0].camera
c.width, c.height, c.zoom = nx, nz, 1.0
kl = float(os.environ.get("KEY", "0.0"))
if kl > 0:  # optional upper-left key light
    key = gfx.DirectionalLight(intensity=kl)
    key.local.position = (cx - 30.0, -60.0, cz + 40.0)
    key.look_at((cx, 0.0, cz))
    scene.add(key)
sm.render()
sm.window.draw()
arr = np.asarray(sm.renderer.snapshot())[..., :3]
# pygfx encodes the linear vertex colours to sRGB on output; decoding once (gamma 2.2) shows FURY's
# |direction| glyph colours and the grey levels above as display values, as in VTK-era DEC glyphs
arr = np.round(255.0 * (arr / 255.0) ** 2.2).astype(np.uint8)
# crop to the voxel grid (the FA quads fill the window; outside is the white background)
# a grid row or column is mostly covered; glyph tips beyond the outermost voxels are cut at the grid edge
covered = (arr < 250).any(-1)
rows, cols = (np.nonzero(covered.mean(ax) > 0.5)[0] for ax in (1, 0))
arr = arr[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
print("camera", c.width, c.height, c.zoom, "crop", arr.shape)
Image.fromarray(arr).save(out)
print("saved", out, arr.shape)
