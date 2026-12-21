"""2D CFD check of the pin-fin cold-plate heat transfer correlation (OpenFOAM).

What is checked: the model's PinFinColdPlate (src/coldplate_loop/coldplate.py) uses the Zukauskas
staggered tube-bank correlation for the pin-to-water heat transfer coefficient. Its calibrated geometry
is D = 0.605 mm pins, transverse and longitudinal pitch 2D, staggered, water at 25 C, Re_Dmax ~ 300 at the
design flow. This script simulates a 2D slice through 16 rows of that pin bank:

  * mesh: gmsh, one row of half-pins on each symmetry plane (y = 0 and y = S_T/2), extruded one cell in z
  * flow: simpleFoam, steady laminar, uniform inlet velocity, symmetry planes top and bottom
  * heat: scalarTransportFoam on the frozen flow, pins at T = 1, inlet T = 0, diffusivity nu/Pr
  * h from the bulk temperature rise and the log-mean temperature difference over the whole bank

Limits (stated, not hidden): 2D (no pin-height or end-wall effects, no fin efficiency: that is applied
separately in the 1D model), constant properties, steady flow with symmetry planes (at Re 600 the steady
solve does not converge on a fine mesh: the wakes shed, so only Re 100 and 300 are reported), 16 rows
(Zukauskas assumes >= 20; the row correction at 16 is about 1 %), and the mesh study at Re 300 has not
fully converged (Nu still falls by ~4 % per halving of the wall cell), so the finest value is an upper
estimate of the 2D answer.

Usage (needs OpenFOAM v1912+ on PATH and `pip install gmsh`):
    python cfd/pinfin_cell/run_case.py            # about 40 minutes on 2 cores; finished cases are reused
    python cfd/pinfin_cell/run_case.py --rerun    # run every case again
Writes cfd/pinfin_cell/results.csv and results/cfd_pinfin_nusselt.png.
"""

from __future__ import annotations

import csv
import math
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
from coldplate_loop.coldplate import zukauskas_Nu  # noqa: E402

# --- geometry and fluid (water at 25 C, as in calibrate_pinfin_to_literature) ---
D = 0.605e-3                    # pin diameter [m]
S = 2.0 * D                     # transverse and longitudinal pitch
N_ROWS = 16
X0 = 3.0 * S                    # inlet length before the first row
LX = X0 + (N_ROWS - 1) * S + 8.0 * S
HY = S / 2.0                    # domain height: half a transverse pitch (symmetry planes)
DZ = D / 10.0                   # one-cell thickness (2D)
NU = 8.900e-4 / 997.09          # kinematic viscosity [m2/s]
PR = 6.135
DT = NU / PR                    # thermal diffusivity [m2/s]

ENV = "source /usr/share/openfoam/etc/bashrc >/dev/null 2>&1 || true; "


def sh(cmd: str, case: Path, log: str) -> None:
    with open(case / log, "w") as fh:
        r = subprocess.run(["bash", "-c", ENV + cmd], cwd=case, stdout=fh, stderr=subprocess.STDOUT)
    if r.returncode != 0:
        raise RuntimeError(f"{cmd} failed, see {case / log}")


def make_mesh(case: Path, refine: float = 1.0) -> None:
    import gmsh

    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add("pinbank")
    occ = gmsh.model.occ
    box = occ.addRectangle(0, 0, 0, LX, HY)
    discs = []
    for i in range(N_ROWS):
        x = X0 + i * S
        y = 0.0 if i % 2 == 0 else HY                 # staggered: alternate rows sit on the two symmetry planes
        discs.append((2, occ.addDisk(x, y, 0, D / 2, D / 2)))
    occ.cut([(2, box)], discs)
    occ.synchronize()

    pin_curves = [c for (dim, c) in gmsh.model.getEntities(1)
                  if gmsh.model.getType(1, c) in ("Circle", "Ellipse")]
    f_dist = gmsh.model.mesh.field.add("Distance")
    gmsh.model.mesh.field.setNumbers(f_dist, "CurvesList", pin_curves)
    gmsh.model.mesh.field.setNumber(f_dist, "Sampling", 200)
    f_th = gmsh.model.mesh.field.add("Threshold")
    gmsh.model.mesh.field.setNumber(f_th, "InField", f_dist)
    gmsh.model.mesh.field.setNumber(f_th, "SizeMin", D / (45 * refine))
    gmsh.model.mesh.field.setNumber(f_th, "SizeMax", D / (12 * refine**0.5))
    gmsh.model.mesh.field.setNumber(f_th, "DistMin", D / (30 * refine))
    gmsh.model.mesh.field.setNumber(f_th, "DistMax", D / 2)
    gmsh.model.mesh.field.setAsBackgroundMesh(f_th)
    gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)

    surf = [s for (_, s) in gmsh.model.getEntities(2)]
    occ.extrude([(2, s) for s in surf], 0, 0, DZ, numElements=[1], recombine=True)
    occ.synchronize()

    groups = {"inlet": [], "outlet": [], "symBottom": [], "symTop": [], "pins": [], "frontAndBack": []}
    tol = 1e-6                                   # OCC pads bounding boxes by ~1e-7 m
    for _, s in gmsh.model.getEntities(2):
        xmin, ymin, zmin, xmax, ymax, zmax = gmsh.model.getBoundingBox(2, s)
        if abs(zmax - zmin) < tol:
            groups["frontAndBack"].append(s)
        elif abs(xmax - xmin) < tol and xmax < tol:
            groups["inlet"].append(s)
        elif abs(xmax - xmin) < tol and abs(xmin - LX) < tol:
            groups["outlet"].append(s)
        elif abs(ymax - ymin) < tol and ymax < tol:
            groups["symBottom"].append(s)
        elif abs(ymax - ymin) < tol and abs(ymin - HY) < tol:
            groups["symTop"].append(s)
        else:
            groups["pins"].append(s)
    for name, ents in groups.items():
        gmsh.model.addPhysicalGroup(2, ents, name=name)
    gmsh.model.addPhysicalGroup(3, [v for (_, v) in gmsh.model.getEntities(3)], name="fluid")

    gmsh.model.mesh.generate(3)
    gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)
    gmsh.write(str(case / "mesh.msh"))
    gmsh.finalize()


HEADER = "FoamFile {{ version 2.0; format ascii; class {cls}; object {obj}; }}\n"


def write(case: Path, rel: str, cls: str, body: str) -> None:
    p = case / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(HEADER.format(cls=cls, obj=p.name) + body)


def setup_case(case: Path, U_in: float) -> None:
    n_iter_flow, n_iter_T = 4000, 3000
    write(case, "system/controlDict", "dictionary", f"""
application simpleFoam; startFrom latestTime; startTime 0; stopAt endTime; endTime {n_iter_flow};
deltaT 1; writeControl timeStep; writeInterval {n_iter_flow}; purgeWrite 0; writeFormat ascii;
writePrecision 10; writeCompression off; timeFormat general; timePrecision 6; runTimeModifiable true;
""")
    write(case, "system/controlDict.T", "dictionary", f"""
application scalarTransportFoam; startFrom latestTime; startTime 0; stopAt endTime;
endTime {n_iter_flow + n_iter_T}; deltaT 1; writeControl timeStep; writeInterval {n_iter_T}; purgeWrite 0;
writeFormat ascii; writePrecision 10; writeCompression off; timeFormat general; timePrecision 6;
runTimeModifiable true;
""")
    write(case, "system/fvSchemes", "dictionary", """
ddtSchemes { default steadyState; }
gradSchemes { default Gauss linear; }
divSchemes { default none; div(phi,U) bounded Gauss linearUpwind grad(U); div(phi,T) bounded Gauss linearUpwind grad(T);
             div((nuEff*dev2(T(grad(U))))) Gauss linear; }
laplacianSchemes { default Gauss linear corrected; }
interpolationSchemes { default linear; }
snGradSchemes { default corrected; }
""")
    write(case, "system/fvSolution", "dictionary", """
solvers {
  p { solver GAMG; smoother GaussSeidel; tolerance 1e-9; relTol 0.05; }
  "(U|T)" { solver smoothSolver; smoother symGaussSeidel; tolerance 1e-10; relTol 0.1; }
}
SIMPLE { consistent yes; nNonOrthogonalCorrectors 1; residualControl { p 1e-7; U 1e-8; T 1e-9; } }
relaxationFactors { equations { U 0.9; T 0.95; } fields { p 1; } }
""")
    write(case, "constant/transportProperties", "dictionary", f"""
transportModel Newtonian; nu [0 2 -1 0 0 0 0] {NU:.6e}; DT [0 2 -1 0 0 0 0] {DT:.6e};
""")
    write(case, "constant/turbulenceProperties", "dictionary", "simulationType laminar;\n")
    common = "symBottom { type symmetryPlane; } symTop { type symmetryPlane; } frontAndBack { type empty; }"
    write(case, "0/U", "volVectorField", f"""
dimensions [0 1 -1 0 0 0 0]; internalField uniform ({U_in:.6e} 0 0);
boundaryField {{ inlet {{ type fixedValue; value uniform ({U_in:.6e} 0 0); }} outlet {{ type zeroGradient; }}
  pins {{ type noSlip; }} {common} }}
""")
    write(case, "0/p", "volScalarField", f"""
dimensions [0 2 -2 0 0 0 0]; internalField uniform 0;
boundaryField {{ inlet {{ type fixedFluxPressure; value uniform 0; }} outlet {{ type fixedValue; value uniform 0; }}
  pins {{ type zeroGradient; }} {common} }}
""")
    write(case, "0/T", "volScalarField", f"""
dimensions [0 0 0 0 0 0 0]; internalField uniform 0;
boundaryField {{ inlet {{ type fixedValue; value uniform 0; }}
  outlet {{ type inletOutlet; inletValue uniform 0; value uniform 0; }}
  pins {{ type fixedValue; value uniform 1; }} {common} }}
""")


def fix_boundary_types(case: Path) -> None:
    p = case / "constant/polyMesh/boundary"
    s = p.read_text()
    for name, typ in (("symBottom", "symmetryPlane"), ("symTop", "symmetryPlane"),
                      ("frontAndBack", "empty"), ("pins", "wall")):
        s = re.sub(rf"({name}\s*\{{\s*type\s+)\w+", rf"\g<1>{typ}", s)
        s = re.sub(rf"({name}\s*\{{[^}}]*?physicalType\s+)\w+", rf"\g<1>{typ}", s)
    p.write_text(s)


def patch_values(path: Path, patch: str) -> np.ndarray:
    """Face values of a boundary patch from an ascii OpenFOAM field file."""
    s = path.read_text()
    m = re.search(rf"\n\s*{patch}\s*\{{(.*?)\n\s*\}}", s, re.S)
    body = m.group(1)
    u = re.search(r"value\s+uniform\s+([-\d.eE+]+)", body)
    if u:
        return np.array([float(u.group(1))])
    n = re.search(r"List<scalar>\s*(\d+)\s*\((.*?)\)", body, re.S)
    return np.array(n.group(2).split(), dtype=float)


def run(Re: float, refine: float = 1.0) -> dict:
    case = HERE / (f"case_Re{Re:g}" + (f"_fine{refine:g}" if refine != 1.0 else ""))
    if case.exists():
        shutil.rmtree(case)
    case.mkdir()
    U_max = Re * NU / D
    U_in = U_max * (S - D) / S                     # continuity: inlet velocity from the minimum free-flow gap
    make_mesh(case, refine)
    setup_case(case, U_in)
    sh("gmshToFoam mesh.msh", case, "log.gmshToFoam")
    fix_boundary_types(case)
    sh("checkMesh", case, "log.checkMesh")
    sh("simpleFoam", case, "log.simpleFoam")
    flow_t = max((d for d in case.iterdir() if re.fullmatch(r"\d+", d.name)), key=lambda d: int(d.name))
    shutil.copy(case / "0/T", flow_t / "T")                 # start the scalar from the converged flow
    shutil.copy(case / "system/controlDict.T", case / "system/controlDict")
    sh("scalarTransportFoam", case, "log.scalarTransportFoam")

    return collect(case, Re, refine)


def collect(case: Path, Re: float, refine: float) -> dict:
    """Read a finished case: bulk outlet temperature -> Nu, inlet pressure -> dp per row."""
    U_in = Re * NU / D * (S - D) / S
    flow_t = max(
        (d for d in case.iterdir() if re.fullmatch(r"\d+", d.name) and (d / "p").exists()),
        key=lambda d: int(d.name),
    )
    last = max((d for d in case.iterdir() if re.fullmatch(r"\d+", d.name)), key=lambda d: int(d.name))
    phi = patch_values(last / "phi", "outlet")
    T_out = patch_values(last / "T", "outlet")
    T_b = float(np.sum(phi * T_out) / np.sum(phi))            # bulk (flux-weighted) outlet temperature
    Q_vol = float(np.sum(phi))                                # m3/s through the slice
    # LMTD over the bank with pins at 1 and inlet at 0: h A = rho cp Q ln(1 / (1 - T_b)),
    # and Nu = h D / k with k = rho cp DT, so Nu = Q ln(1 / (1 - T_b)) D / (A DT)
    A = N_ROWS * math.pi * D / 2 * DZ                         # half a pin per row in the half-pitch slice
    Nu = Q_vol * math.log(1.0 / (1.0 - T_b)) * D / (A * DT)
    p_in = patch_values(flow_t / "p", "inlet")                # inlet faces are equal-sized (uniform z, x = 0)
    dp_Pa = float(np.mean(p_in)) * 997.09                     # kinematic pressure -> Pa (outlet p = 0)
    cells = int(re.search(r"cells:\s+(\d+)", (case / "log.checkMesh").read_text()).group(1))
    return dict(Re=Re, refine=refine, U_in=U_in, cells=cells, T_bulk_out=T_b, Nu_cfd=Nu, Nu_zukauskas=zukauskas_Nu(Re, PR),
                dp_per_row_kPa=dp_Pa / N_ROWS / 1e3)


if __name__ == "__main__":
    rows = []
    # mesh study at the design Re (wall cells D/45, D/90, D/180), then Re 100 on the finest mesh.
    # Re 600 is left out: on the fine mesh the steady solver stalls at residuals ~2e-3 because the pin
    # wakes shed vortices; a steady 2D model does not apply there (it needs a transient run).
    cases = ((300.0, 1.0), (300.0, 2.0), (300.0, 4.0), (100.0, 4.0))
    rerun = "--rerun" in sys.argv
    for Re, refine in cases:
        case = HERE / (f"case_Re{Re:g}" + (f"_fine{refine:g}" if refine != 1.0 else ""))
        done = case.exists() and len([d for d in case.iterdir() if re.fullmatch(r"\d+", d.name)]) >= 3
        r = collect(case, Re, refine) if done and not rerun else run(Re, refine)
        r["ratio"] = r["Nu_cfd"] / r["Nu_zukauskas"]
        rows.append(r)
        print(f"Re {Re:5.0f} (mesh x{refine:g}): {r['cells']} cells, Nu CFD {r['Nu_cfd']:6.2f}, Zukauskas {r['Nu_zukauskas']:6.2f} "
              f"(ratio {r['ratio']:.2f}), dp/row {r['dp_per_row_kPa']:.3f} kPa", flush=True)
    with open(HERE / "results.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    Re_line = np.linspace(80, 450, 200)
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.plot(Re_line, [zukauskas_Nu(r, PR) for r in Re_line], "k-", label="Zukauskas (used in the model)")
    fine = [r for r in rows if r["refine"] == 4.0]
    coarse = [r for r in rows if r["refine"] != 4.0]
    ax.plot([r["Re"] for r in fine], [r["Nu_cfd"] for r in fine], "o", color="C3", ms=8,
            label="2D CFD, finest mesh (wall cells D/180)")
    ax.plot([r["Re"] for r in coarse], [r["Nu_cfd"] for r in coarse], "x", color="0.4", ms=8,
            label="2D CFD, coarser meshes (D/45, D/90)")
    ax.axvline(301, color="0.5", ls=":", lw=1)
    ax.text(306, ax.get_ylim()[0] + 1, "lab test point\nRe 301 (loop: Re ~84)", fontsize=8, color="0.3")
    ax.set(xlabel="Re (pin diameter, max velocity)", ylabel="Nu = hD/k",
           title=f"Staggered pin bank, S/D = 2, water Pr {PR:.2f}, {N_ROWS} rows")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(ROOT / "results/cfd_pinfin_nusselt.png", dpi=150)
    print("wrote cfd/pinfin_cell/results.csv and results/cfd_pinfin_nusselt.png")
