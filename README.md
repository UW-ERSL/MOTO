<h1 align="center">
  <a href="https://arxiv.org/abs/2603.14596">
    MOTO: Topology Optimization for Large Deformations via an Implicit Material Point Method
  </a>
</h1>

<p align="center">
  <a href="https://sites.google.com/view/rahulkp/home">Rahul Kumar Padhy</a>,
  <a href="https://scholar.google.com/citations?user=9wCpPIkAAAAJ&hl=en">Aaditya Chandrasekhar</a>,
  <a href="https://scholar.google.com/citations?hl=en&user=hqoL27AAAAAJ&view_op=list_works&sortby=pubdate">Krishnan Suresh</a>
</p>


## Abstract

The Finite element method (FEM) has long served as the computational backbone for topology optimization (TO). However, for designing structures undergoing large deformations, conventional FEM-based TO often exhibits numerical instabilities due to severe mesh distortions, tangling, and large rotations, consequently leading to convergence failures.
To address this challenge, we present a TO framework based on the Material Point Method (MPM). MPM is a hybrid Lagrangian-Eulerian particle method, well-suited for simulating large deformations. In particular, we present an end-to-end differentiable implicit MPM framework for designing structures undergoing quasi-static hyperelastic large deformations. The effectiveness of the approach is demonstrated through validation studies encompassing both single and multi-material designs, including the design of compliant soft robotic grippers.

## Citation

If you use MOTO in your research, please consider citing it.

```bibtex
@misc{padhy2026mototopologyoptimizationlarge,
      title={MOTO: Topology Optimization for Large Deformations via an Implicit Material Point Method}, 
      author={Rahul Kumar Padhy and Aaditya Chandrasekhar and Krishnan Suresh},
      year={2026},
      eprint={2603.14596},
      archivePrefix={arXiv},
      primaryClass={cs.CE},
      url={https://arxiv.org/abs/2603.14596}, 
}
