from . import _C
import numpy as np

__version__="0.0.7"

class TSDF:
    def __init__(self):
        self.tsdf=_C.TSDF()
    
    def addGrids(self, xmin, ymin, zmin, xmax, ymax, zmax, voxel_size, sdf_trunc, depth_trunc):
        self.tsdf.addGrids(xmin,ymin,zmin,xmax,ymax,zmax,voxel_size,sdf_trunc,depth_trunc)

    def Gaussian_Integration(self, means: np.ndarray, sh: np.ndarray, normal: np.ndarray, u: np.ndarray, v: np.ndarray, scale: np.ndarray, opacity: float, vox_scale: float):
        self.tsdf.Gaussian_Integration(means, sh, normal, u, v, scale, opacity, vox_scale)

    def extract_mesh(self):
        self.tsdf.Marching_Cubes()
        points=self.tsdf.getPoints()
        triangles = self.tsdf.getTriangles()
        colors=self.tsdf.getColors()
        return points, triangles, colors