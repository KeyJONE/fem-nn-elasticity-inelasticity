# FEM-NN examples in elasticity and inelasticity

## [Shear-loaded beam with a circular hole](Elasticity_FEM_NN_example3_ZHL/)

A linearly varying shear traction acts on the top edge of a plane-stress beam. The example compares displacements, stresses, and stress divergence from FEM-NN, an energy-based network (DFEM), and a strong-form PINN against a refined finite element solution.

[![Beam geometry, applied shear traction, and finite element meshes](Elasticity_FEM_NN_example3_ZHL/figures/Fig08_beam_geometry_meshes.png)](Elasticity_FEM_NN_example3_ZHL/figures/Fig08_beam_geometry_meshes.pdf)

## [Tensile load identification in a cube with a spherical cavity](spherical_cavity_load_identification/)

FEM-NN and finite element second-order cone programming (FE-SOCP) estimate the tensile traction from sparse displacement measurements on an octant mesh. A baseline study uses 20 observation sets at 3% noise. A sweep of the equilibrium weight uses five of those sets at both 3% and 9% noise, with the same sampled nodes and noise draws at both levels.

![Cube under tension, octant model, and graded hexahedral mesh](spherical_cavity_load_identification/results/octant_hex8_mesh_1764_graded.png)

## [Cyclic loading of a notched plate](j2_notched_plate_plane_strain_bbar/)

A plane-strain plate undergoes tensile loading, unloading, and reverse loading. NFEM-EP minimizes the residual on the free degrees of freedom. Both NFEM-EP and the reference FEM use a two-dimensional B-bar correction, eight Gauss points per Hex8 element, and three-dimensional J2 plasticity with isotropic hardening. A [separate training script](j2_notched_plate_plane_strain_bbar/train_dfem.py) implements the one-point dimensionless deep energy method (DEM). [Background on the 2D B-bar correction (in Chinese)](https://mp.weixin.qq.com/s/7Tn-LuvGMfGxOUnXCqdwWQ).

![Notched plate mesh, displacement constraints, and three-step loading history](j2_notched_plate_plane_strain_bbar/data/notched_plate_geometry_loading.png)

## [Indentation of a three-dimensional elastoplastic block](block3d_adam_lbfgs/)

A square patch at the center of the top face is pressed into a nearly incompressible, perfectly plastic block. The standard three-dimensional B-bar formulation distributes the volumetric strain correction equally among all three normal strains. FEM-NN predictions are compared with Abaqus over five load steps, with 3 and 30 input features compared in the first two.

All five load steps can be replotted from the saved fields. **Training from a fresh download must start at load step 1** because the published results omit the training checkpoints. A local training run writes the checkpoints needed to resume later. [Training and restart instructions](block3d_adam_lbfgs/README.md)

![Block geometry, centered loading patch, and boundary conditions](block3d_adam_lbfgs/block_center_load.svg)
