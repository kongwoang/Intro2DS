"""Draw what a binding pocket is, from the deposited coordinates of one benchmark structure.

Panel A is a secondary-structure cartoon of the whole chain: helices as ribbons, strands as
arrows, loops as tubes, drawn back to front so the projection reads as depth. The secondary
structure is the depositor's own annotation, read from the mmCIF (_struct_conf and
_struct_sheet_range), not re-derived.

Panel B is the pocket itself: the ligand as sticks in element colours, surrounded by the side
chains of every residue the 6 A rule selects.

Nothing is illustrative -- every atom plotted comes from the file.

    python make_pocket_figure.py 1e66 out.pdf path/to/1e66.cif.gz
"""
import gzip
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.collections import LineCollection, PolyCollection
from scipy.interpolate import splev, splprep
from Bio.PDB.MMCIFParser import MMCIFParser
from Bio.PDB.MMCIF2Dict import MMCIF2Dict

RADIUS = 6.0
SKIP = {"HOH", "DOD", "SO4", "PO4", "GOL", "EDO", "ACT", "CL", "NA", "MG", "CA", "ZN",
        "K", "MN", "FE", "NI", "CU", "CD", "IOD", "BR", "PEG", "MPD", "TRS", "DMS",
        "NAG", "MAN", "BMA", "FUC", "GAL", "NDG"}

HELIX  = np.array([0.86, 0.33, 0.33])
STRAND = np.array([0.02, 0.36, 0.52])
LOOP   = np.array([0.62, 0.66, 0.70])
POCKET = np.array([0.20, 0.60, 0.55])
ELEM = {"C": (0.30, 0.32, 0.35), "N": (0.16, 0.34, 0.75), "O": (0.83, 0.22, 0.18),
        "S": (0.82, 0.66, 0.12), "P": (0.90, 0.50, 0.10), "F": (0.40, 0.75, 0.40),
        "CL": (0.30, 0.70, 0.30), "BR": (0.60, 0.30, 0.15)}


def heavy(res):
    return [a for a in res if a.element != "H"]


def elem_colour(a):
    return ELEM.get(a.element.strip().upper(), (0.55, 0.35, 0.70))


def secondary_structure(cif_path, chain):
    """helix and strand ranges exactly as the depositor annotated them"""
    d = MMCIF2Dict(gzip.open(cif_path, "rt"))

    def ranges(prefix):
        beg = d.get(f"{prefix}.beg_auth_seq_id") or d.get(f"{prefix}.beg_label_seq_id")
        end = d.get(f"{prefix}.end_auth_seq_id") or d.get(f"{prefix}.end_label_seq_id")
        ch = d.get(f"{prefix}.beg_auth_asym_id") or d.get(f"{prefix}.beg_label_asym_id")
        if not beg:
            return []
        if isinstance(beg, str):
            beg, end, ch = [beg], [end], [ch]
        out = []
        for b, e, c in zip(beg, end, ch):
            if c != chain:
                continue
            try:
                out.append((int(b), int(e)))
            except (TypeError, ValueError):
                pass
        return out

    return ranges("_struct_conf"), ranges("_struct_sheet_range")


def smooth(points, per_seg=10):
    if len(points) < 4:
        return points
    tck, _ = splprep(points.T, s=0, k=min(3, len(points) - 1))
    u = np.linspace(0, 1, max(len(points) * per_seg, 8))
    return np.array(splev(u, tck)).T


def ribbon(path2, width, taper=False):
    """turn a 2-D path into a filled band; taper makes the last fifth an arrowhead"""
    d = np.gradient(path2, axis=0)
    n = np.stack([-d[:, 1], d[:, 0]], axis=1)
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    n = n / np.where(ln == 0, 1, ln)
    w = np.full(len(path2), float(width))
    if taper and len(path2) > 8:
        head = max(4, len(path2) // 5)
        w[-head:] = np.linspace(width * 2.1, 0.05, head)
    w = w[:, None]
    return np.vstack([path2 + n * w, (path2 - n * w)[::-1]])


def draw_cartoon(ax, ca3, resnums, helices, strands):
    kind = np.zeros(len(resnums), dtype=int)           # 0 loop, 1 helix, 2 strand
    for b, e in helices:
        kind[(resnums >= b) & (resnums <= e)] = 1
    for b, e in strands:
        kind[(resnums >= b) & (resnums <= e)] = 2

    c = ca3.mean(0)
    _, _, vt = np.linalg.svd(ca3 - c, full_matrices=False)
    proj, dax = vt[:2], vt[2]

    pieces, i = [], 0
    while i < len(kind):
        j = i
        while j + 1 < len(kind) and kind[j + 1] == kind[i]:
            j += 1
        pieces.append((kind[i], max(0, i - 1), min(len(kind) - 1, j + 1)))
        i = j + 1

    drawn = []
    for k, a, b in pieces:
        seg = ca3[a:b + 1]
        if len(seg) < 2:
            continue
        s3 = smooth(seg)
        drawn.append((float(((s3 - c) @ dax).mean()), k, (s3 - c) @ proj.T))

    zs = np.array([d[0] for d in drawn])
    lo, hi = zs.min(), zs.max()
    for z, k, s2 in sorted(drawn, key=lambda t: t[0]):         # back to front
        t = 0.30 + 0.70 * (z - lo) / (hi - lo + 1e-9)          # depth cue
        if k == 1:
            ax.add_collection(PolyCollection(
                [ribbon(s2, 1.25)], facecolors=[1 - (1 - HELIX) * t],
                edgecolors="white", linewidths=0.35, zorder=2))
        elif k == 2:
            ax.add_collection(PolyCollection(
                [ribbon(s2, 0.9, taper=True)], facecolors=[1 - (1 - STRAND) * t],
                edgecolors="white", linewidths=0.35, zorder=2))
        else:
            ax.plot(s2[:, 0], s2[:, 1], "-", lw=0.8 + 0.7 * t,
                    color=1 - (1 - LOOP) * t, solid_capstyle="round", zorder=1)
    return proj, c


def sticks(ax, atoms, proj, c, dax, lw, zorder, fixed=None, cutoff=1.95):
    xyz = np.array([a.coord for a in atoms])
    p2 = (xyz - c) @ proj.T
    z = (xyz - c) @ dax
    lo, hi = z.min(), z.max()
    d = np.linalg.norm(xyz[:, None, :] - xyz[None, :, :], axis=2)
    segs, cols = [], []
    for i in range(len(atoms)):
        for j in range(i + 1, len(atoms)):
            if d[i, j] >= cutoff:
                continue
            mid = (p2[i] + p2[j]) / 2
            t = 0.45 + 0.55 * ((z[i] + z[j]) / 2 - lo) / (hi - lo + 1e-9)
            for idx, pt in ((i, p2[i]), (j, p2[j])):
                base = np.array(fixed) if fixed is not None else np.array(elem_colour(atoms[idx]))
                segs.append([pt, mid])
                cols.append(tuple(1 - (1 - base) * t))
    if segs:
        ax.add_collection(LineCollection(segs, colors=cols, linewidths=lw,
                                         capstyle="round", zorder=zorder))
    return p2


def main(code, out_pdf, cif):
    model = next(MMCIFParser(QUIET=True).get_structure(
        code, gzip.open(cif, "rt")).get_models())

    lig = None
    for ch in model:
        for res in ch:
            if res.id[0] == " " or res.get_resname().strip() in SKIP:
                continue
            if len(heavy(res)) >= 6 and (lig is None or len(heavy(res)) > len(heavy(lig))):
                lig = res
    if lig is None:
        raise SystemExit(f"{code}: no co-crystallised ligand")
    lig_atoms = heavy(lig)
    lig_xyz = np.array([a.coord for a in lig_atoms])

    pock = []
    for ch in model:
        for res in ch:
            if res.id[0] != " ":
                continue
            atoms = heavy(res)
            if not atoms:
                continue
            xyz = np.array([a.coord for a in atoms])
            if np.linalg.norm(xyz[:, None, :] - lig_xyz[None, :, :], axis=2).min() <= RADIUS:
                pock.append(res)

    chain = max(model, key=lambda c: sum(1 for r in c if r.id[0] == " "))
    ca = [(r.id[1], r["CA"].coord) for r in chain if r.id[0] == " " and "CA" in r]
    resnums, ca3 = np.array([n for n, _ in ca]), np.array([x for _, x in ca])
    helices, strands = secondary_structure(cif, chain.id)

    print(f"{code}: ligand {lig.get_resname().strip()} ({len(lig_atoms)} heavy atoms)")
    print(f"  chain {chain.id}: {len(ca3)} residues, {len(helices)} helices, "
          f"{len(strands)} strands (depositor annotation)")
    print(f"  pocket: {len(pock)} residues within {RADIUS:.0f} A of the ligand")

    fig, (axA, axB) = plt.subplots(1, 2, figsize=(9.0, 4.0))

    proj, c = draw_cartoon(axA, ca3, resnums, helices, strands)
    L = (lig_xyz - c) @ proj.T
    axA.scatter(L[:, 0], L[:, 1], s=30, color=(0.98, 0.45, 0.05), zorder=8,
                edgecolors="white", linewidths=0.5)
    axA.annotate("the ligand", L.mean(0), textcoords="offset points", xytext=(52, 30),
                 fontsize=8.5, color=(0.78, 0.30, 0.02), zorder=10, fontweight="bold",
                 path_effects=[pe.withStroke(linewidth=2.6, foreground="white")],
                 arrowprops=dict(arrowstyle="-", lw=1.0, color=(0.78, 0.30, 0.02),
                                 shrinkA=0, shrinkB=6,
                                 path_effects=[pe.withStroke(linewidth=2.4,
                                                             foreground="white")]))
    axA.set_title(f"one chain — {len(ca3)} residues, {len(helices)} helices, "
                  f"{len(strands)} strands", fontsize=8.5, color="0.3")
    for lbl, col in (("helix", HELIX), ("strand", STRAND), ("loop", LOOP)):
        axA.plot([], [], "-", lw=3.4, color=col, label=lbl)
    axA.legend(loc="lower left", frameon=False, fontsize=7.5, labelspacing=0.28,
               handlelength=1.3, borderpad=0.0)

    pock_atoms = [a for r in pock for a in heavy(r)]
    c2 = np.vstack([lig_xyz, np.array([a.coord for a in pock_atoms])]).mean(0)
    _, _, vt2 = np.linalg.svd(lig_xyz - lig_xyz.mean(0), full_matrices=False)
    proj2, dax2 = vt2[:2], vt2[2]
    for r in pock:
        sticks(axB, heavy(r), proj2, c2, dax2, lw=1.1, zorder=3, fixed=POCKET)
    sticks(axB, lig_atoms, proj2, c2, dax2, lw=3.6, zorder=6)
    P = (lig_xyz - c2) @ proj2.T
    axB.scatter(P[:, 0], P[:, 1], s=9, zorder=7,
                color=[elem_colour(a) for a in lig_atoms])
    axB.set_title(f"the pocket — the {len(pock)} residues within {RADIUS:.0f} Å of it",
                  fontsize=8.5, color="0.3")

    axB.autoscale_view()
    x0, x1 = axB.get_xlim(); y0, y1 = axB.get_ylim()
    bx, by = x0 + 0.05 * (x1 - x0), y0 + 0.05 * (y1 - y0)
    axB.plot([bx, bx + RADIUS], [by, by], "-", lw=1.4, color="0.4", zorder=9)
    for e in (bx, bx + RADIUS):
        axB.plot([e, e], [by - 0.45, by + 0.45], "-", lw=1.4, color="0.4", zorder=9)
    axB.annotate(f"{RADIUS:.0f} Å", (bx + RADIUS / 2, by), textcoords="offset points",
                 xytext=(0, 4), ha="center", fontsize=7.5, color="0.4", zorder=9)

    for ax in (axA, axB):
        ax.autoscale_view()
        ax.set_aspect("equal")
        ax.axis("off")
    fig.tight_layout(pad=0.3)
    fig.savefig(out_pdf, bbox_inches="tight", transparent=True)
    print("wrote", out_pdf)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
