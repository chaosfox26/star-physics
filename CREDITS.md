# Credits & Acknowledgments

All authorship, contributor credits, and third-party acknowledgments for `ANEPhysics` belong strictly in this document — never embedded directly in source code, test filenames, or build targets.

## Maintainers & Contributors

- _Project maintainer and contributor entries intentionally left blank until explicitly added._

## Technical Review & Acknowledgments

- _Reviewers and community acknowledgments intentionally left blank until explicitly added._

## Mathematical Methods & Platform Frameworks

- **Rigid-body dynamics & gravity:** Classical Newtonian mechanics, quaternion integration, and impulse/spring-damper contact models.
- **Ray-triangle intersection:** Watertight Möller–Trumbore ray-triangle algorithm.
- **Fluid & wave simulation:** 2D incompressible Navier–Stokes advection with Jacobi pressure projection; 9-point isotropic Laplacian wave propagation.
- **Platform frameworks:** Apple Metal (display-only rendering and `MTLSharedEvent` synchronization), `IOSurface`, `IOKit`, `Cocoa`, `QuartzCore`, and `AppleNeuralEngine.framework` (private local R&D interface).
