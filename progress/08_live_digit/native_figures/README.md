# Native model figures for the report

These are the native-source replacements for the two placeholders in Appendix B.
They are optional visual supplements; the quantitative evidence remains in the
saved JSON artifacts.

## Figure 9 - native INTERCONNECT layout

![Figure 9](figure9_interconnect_native.png)

- Source: `progress/07_lumerical/mnist16/seed_20261109.icp`
- Real INTERCONNECT elements from the 16-channel SVD circuit: both 120-MZI
  meshes, 16 amplitude attenuators, input/output phase banks.
- The 1,440 individual elements were arranged on a grid for visibility and
  exported with INTERCONNECT `exportimage`.
- This is a layout export, **not a new simulation result**. It does not add
  numerical evidence beyond the saved circuit matrix.

Suggested caption:

> **Figure 9.** Native INTERCONNECT layout of the 16-channel optical matrix
> layer used for the MNIST linear stage. The exported `.icp` contains both
> 120-MZI Clements meshes, the 16 amplitude attenuators, and the input/output
> phase banks. Elements were rearranged for legibility; this is a circuit-layout
> export, not an additional simulation result.

## Figure 10 - native FDE mode profile

![Figure 10](figure10_fde_mode_profile.png)

- Source: `progress/07_lumerical/device_fde/soi_waveguide_fde.lms`
- Solver: MODE FDE, 2D X-normal, 1550 nm
- Geometry: Si 0.50 x 0.22 um on SiO2; y/z span 3 / 2 um
- Mesh: 80 x 80 cells
- Result: quasi-TE0, `neff = 2.44267`, TE fraction = 98.58%
- Field data (`E`) was exported from the native FDE result and plotted as
  normalized `|E|^2`; this is a device-level mode profile, not a 16-channel
  system simulation and not a converged full-vector field map.

Suggested caption:

> **Figure 10.** Native MODE FDE quasi-TE0 mode profile of the 0.50 x 0.22 um
> silicon waveguide at 1550 nm. FDE 2D X-normal, y/z span 3/2 um, 80 x 80 mesh;
> neff = 2.44267 and TE fraction = 98.58%. This is a device-level mode result,
> not a system-level field map.

## Figure 11 - native single MZI

![Figure 11](figure11_single_mzi_native.png)

- Built with the project's own `add_mzi()` model from
  `lumerical/interconnect.py`.
- Shows the real INTERCONNECT elements: one input phase shifter, two 2x2
  couplers, one arm phase shifter, and two output phase shifters.
- Representative gate values: `phi = 0.7 rad`, `theta = 0.8 rad`; the arm
  phase is `2*theta = 1.6 rad`, and the output phase is `-theta = -0.8 rad`.
- Exported as native SVG from INTERCONNECT and rendered at high resolution.
  Layout is arranged for legibility; not a new simulation result.

Suggested caption:

> **Figure 11.** Native INTERCONNECT single-MZI layout used by the 16-channel
> mesh. Two 2x2 couplers are connected by an arm phase shifter (2theta), with
> input phase phi and output phase -theta. Representative values phi = 0.7 rad
> and theta = 0.8 rad. Layout only, not an additional simulation result.

## Reproduction

Both figures were generated locally with the bundled Lumerical Python
environment from the `.icp` / `.lms` files above. Generating them does not rerun
the 16-channel SVD/INTERCONNECT validation; Figure 10 only reruns the small 2D
FDE mode solve used for the mode profile.
