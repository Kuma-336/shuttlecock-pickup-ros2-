import numpy as np
import open3d as o3d

def estimate_cylinder_axis_from_head(points_xyz, k=30, ransac_tau=2.0, iters=2):
    """
    points_xyz: (N,3) numpy array, 只包含“球头圆柱/半球”的点
    返回: C(3,), u(3,), R(float)
    """
    p = np.asarray(points_xyz, dtype=np.float64)
    # 估计法向
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(p))
    pcd.estimate_normals(o3d.geometry.KDTreeSearchParamKNN(k))
    n = np.asarray(pcd.normals, dtype=np.float64)

    def axis_from_normals(nrm):
        M = nrm.T @ nrm
        w, V = np.linalg.eigh(M)
        u = V[:, np.argmin(w)]
        u = u / (np.linalg.norm(u) + 1e-12)
        return u

    def circle_fit_2d(x, y):
        # 线性圆拟合: x^2 + y^2 + A x + B y + C = 0
        A = np.stack([x, y, np.ones_like(x)], axis=1)
        b = -(x*x + y*y)
        sol, *_ = np.linalg.lstsq(A, b, rcond=None)
        A1, B1, C1 = sol
        cx, cy = -A1/2.0, -B1/2.0
        R = np.sqrt(max(1e-12, cx*cx + cy*cy - C1))
        return cx, cy, R

    def build_plane_basis(u):
        # 任选一个不平行的向量做基
        a = np.array([1.0, 0.0, 0.0])
        if abs(np.dot(a, u)) > 0.9:
            a = np.array([0.0, 1.0, 0.0])
        e1 = a - np.dot(a, u) * u
        e1 /= (np.linalg.norm(e1) + 1e-12)
        e2 = np.cross(u, e1)
        e2 /= (np.linalg.norm(e2) + 1e-12)
        return e1, e2

    # 迭代精炼
    mask = np.ones(len(p), dtype=bool)
    C = None; u = None; R = None
    for _ in range(max(1, iters)):
        p_use = p[mask]
        n_use = n[mask]
        # 1) 轴方向
        u = axis_from_normals(n_use)
        # 2) 正交投影 & 圆拟合
        e1, e2 = build_plane_basis(u)
        proj = p_use - (p_use @ u)[:, None] * u   # 投影到与u正交的平面
        x = proj @ e1;  y = proj @ e2
        cx, cy, R = circle_fit_2d(x, y)
        c_perp = cx * e1 + cy * e2
        C = c_perp + (p_use.mean(axis=0) @ u) * u
        # 3) 内点更新（鲁棒）
        radial = np.linalg.norm((p - C) - ((p - C) @ u)[:, None] * u, axis=1)
        mask = np.abs(radial - R) < float(ransac_tau)

    return C, u, R

# 例：从文件读点（可换成相机采集）
# pcd = o3d.io.read_point_cloud("head_points.pcd")
# C, u, R = estimate_cylinder_axis_from_head(np.asarray(pcd.points))
# print("Axis point C:", C, "Axis dir u:", u, "Radius ~", R)
