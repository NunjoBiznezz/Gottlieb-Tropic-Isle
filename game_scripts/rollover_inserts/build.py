#!/usr/bin/env python3
"""Rollover button inserts (purple / green) for Tropic Isle's ON PURPLE / ON GREEN panels.

Copy of an original Gottlieb rollover playfield insert (for the 16509 5/8in beveled
button), measured by Doug from an unbroken one. Same shape for both colours - the
colour is the filament.

The original is a standard 1-3/16in (30 mm) round insert - a cup: a thin face with a
thin skirt round it, open underneath, 23/64in (9 mm) tall - with:
  - a hole through the face, leaving a 7/32in lip (reads as a 3/64in-deep recess)
  - a disc, 3/64in thick, glued centred under the face, overlapping the face hole
    by 1/16in all round, with a hole 11/32in in from the outside of the insert
Measured from the outside edge, as Doug measured them; the diameters follow from --od.
  - three 45-degree triangular ribs inside, 120 degrees apart: each sits against the
    underside of the face, is joined to the skirt wall, and its sloped edge runs down
    to the bottom outer corner of the disc, so it stiffens the disc as well

Written as one piece, face down on the bed (smoothest playfield face, no supports).
--parts writes the cup and disc separately to glue up like the original.

Sizes in inches; STLs are in millimetres.
Needs: pip install trimesh manifold3d
"""
import argparse, os
import trimesh

IN = 25.4
here = os.path.dirname(os.path.abspath(__file__))

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--od", type=float, default=1.181, help="outside diameter, in (30 mm; nominal 1-3/16)")
p.add_argument("--height", type=float, default=23/64, help="overall height (face + skirt), in")
p.add_argument("--face", type=float, default=3/64, help="face thickness, in")
p.add_argument("--wall", type=float, default=1/16, help="skirt wall thickness, in (MEASURE)")
p.add_argument("--lip", type=float, default=7/32, help="face lip width, outside edge to face hole, in")
p.add_argument("--inner", type=float, default=11/32, help="outside edge to the disc's hole, in")
p.add_argument("--overlap", type=float, default=1/16, help="disc overlap under the face, each side, in")
p.add_argument("--disc-t", type=float, default=3/64, help="disc thickness, in")
p.add_argument("--ribs", type=int, default=3, help="number of triangular ribs (0 = none)")
p.add_argument("--rib-t", type=float, default=1/16, help="rib thickness, in (MEASURE)")
p.add_argument("--rib-angle", type=float, default=45, help="rib slope from the face, degrees")
p.add_argument("--fit", type=float, default=0.0, help="taken off the OD for a glue fit, in")
p.add_argument("--proud", type=float, default=0.0, help="extra face thickness to sand flush after gluing, in")
p.add_argument("--plain", action="store_true", help="also write a plain 1-3/16in insert (same cup, solid face, no disc or ribs)")
p.add_argument("--parts", action="store_true", help="write cup and disc as separate STLs")
p.add_argument("--out", default=os.path.join(here, "..", "..", "inserts"), help="output folder")
a = p.parse_args()

od = a.od - a.fit
a.face_hole = a.od - 2 * a.lip
a.hole = a.od - 2 * a.inner
a.disc_d = a.face_hole + 2 * a.overlap
assert a.hole < a.face_hole < a.disc_d < od - 2 * a.wall, "diameters don't nest"
seg = 256
H, F, T = a.height * IN, (a.face + a.proud) * IN, a.disc_t * IN
H += a.proud * IN

def cyl(d, z0, z1):              # d in inches, z in mm; z = 0 is the playfield face (on the bed)
    c = trimesh.creation.cylinder(radius=d / 2 * IN, height=z1 - z0, sections=seg)
    c.apply_translation([0, 0, (z0 + z1) / 2])
    return c

diff = lambda *m: trimesh.boolean.difference(list(m), engine="manifold")
cup = diff(cyl(od, 0, H), cyl(od - 2 * a.wall, F, H + 1), cyl(a.face_hole, -1, F + 1))
disc = diff(cyl(a.disc_d, F, F + T), cyl(a.hole, F - 1, F + T + 1))

# ribs: right triangle in a radial plane, against the face underside and the skirt wall,
# sloped edge from the disc's bottom outer corner up the wall at --rib-angle
import math
import numpy as np
Ri = (od - 2 * a.wall) / 2 * IN          # skirt inner radius, mm
Rd = a.disc_d / 2 * IN                   # disc radius, mm
rib_depth = F + T + (Ri - Rd) * math.tan(math.radians(a.rib_angle))
rib_depth = min(rib_depth, H)
ribs = []
for k in range(a.ribs):
    e = 0.2                              # overlap into the face / wall / disc so it fuses
    pts = [(Rd - e, F - e), (Ri + e, F - e), (Ri + e, rib_depth), (Rd, F + T), (Rd - e, F + T)]
    w = a.rib_t * IN / 2                 # convex outline (x = radius, z = depth), extruded along y
    r = trimesh.convex.convex_hull(np.array([(x, y, z) for x, z in pts for y in (-w, w)]))
    r.apply_transform(trimesh.transformations.rotation_matrix(2 * math.pi * k / a.ribs, [0, 0, 1]))
    ribs.append(r)
if ribs:
    cup = trimesh.boolean.union([cup] + ribs, engine="manifold")

os.makedirs(a.out, exist_ok=True)
if a.parts:
    disc.apply_translation([0, 0, -F])
    out = {"cup": cup, "disc": disc}
else:
    one = trimesh.boolean.union([cup, disc], engine="manifold")
    assert one.is_watertight
    out = {"": one}
for colour in ("purple", "green"):
    for name, m in out.items():
        f = os.path.join(a.out, f"rollover insert - {colour}{' ' + name if name else ''}.stl")
        m.export(f)
        print("wrote", os.path.relpath(f))
if a.plain:
    plain = diff(cyl(od, 0, H), cyl(od - 2 * a.wall, F, H + 1))
    assert plain.is_watertight
    for colour in ("purple", "green"):
        f = os.path.join(a.out, f"plain insert - {colour}.stl")
        plain.export(f)
        print("wrote", os.path.relpath(f))
print(f"cup {od:.3f}in x {H/IN:.3f}in ({H:.2f} mm), face {F/IN:.3f}in with {a.face_hole:.3f}in hole, "
      f"wall {a.wall:.3f}in; {a.ribs} ribs {a.rib_t:.3f}in thick, {rib_depth/IN:.3f}in deep at the wall; disc {a.disc_d:.3f} x {a.disc_t:.3f}in, hole {a.hole:.3f}in")
