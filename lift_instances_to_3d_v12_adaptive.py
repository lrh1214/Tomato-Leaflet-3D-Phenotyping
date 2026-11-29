# -*- coding: utf-8 -*-
"""
lift_instances_to_3d.py  (v11 adaptive sparse-track support + per-frame intrinsics + calibrated distortion)
=============================
把 SAM2 的「跨帧一致 2D 实例标签」投影融合到 nerfstudio 导出的 3D 点云。

v9 在 v8 基础上重点解决“茎秆/非叶点只因少量叶片命中而被强行归为叶片”的问题：
  1) 新增 best-support = 最佳叶片票数 / 可见帧数，把背景帧作为拒绝证据；
  1b) 稀疏可见叶片使用自适应 min-votes：不会超过该点实际可见帧数；
  1c) 新增 min-visible-frames，排除只在单帧误命中的点；
  2) 新增逐实例 mask 轻度腐蚀，只让更可靠的叶片内部区域投票；
  3) label-radius 回退改为邻域多数一致性，不再“遇到第一个非零标签就拿走”；
  4) 输出每个点的 votes/visible/fg_ratio/support/confidence 到 PLY，便于定位茎秆；
  5) 保留 v8 的前景-only voting、z-buffer、confidence、margin 等机制。

v8 已有能力：
  1) 背景 ID=0 不再参与 argmax；
  2) 加入 z-buffer 可见性过滤，减少遮挡叶片互相串 ID；
  3) 搜索阶段与最终阶段统一尺度 k 的应用顺序；
  4) 增加前景置信度、票差、前景可见比例过滤；
  5) 支持投影点附近小范围寻找非零标签，缓解 1~2 像素错位。

v7 的坐标搜索仍保留：在「帧变换 × 尺度 × 符号」之外，再叠加【24 种坐标轴
朝向约定】(全部保持手性的轴置换/翻转，即 24 阶旋转群)。这是 v6 大面积
命中率低于随机基线后，最可能的缺失维度（up 轴约定 / 导出器坐标约定差异）。

搜索空间：
  帧变换 mode : raw / inv((P/s-t)@R) / invT((P/s-t)@R.T) / ts(((P-t)/s)@R)
  轴朝向  g   : 24 个 signed-permutation 旋转（含 x↔y↔z 轴交换）
  尺度    k   : logspace 0.02~50（粗扫）+ 局部细化
  图像符号    : sx,sy,sz 各自 ±1（相机 up/down、左右、深度约定）
择优依据：覆盖率 F1 = 投影点既落在掩膜上、又覆盖掩膜（含去坍缩校验）。

用法：
  python lift_instances_to_3d_v7.py \
      --transforms /hy-tmp/nerfstudio_data/transforms.json \
      --labels     /hy-tmp/sam2_video_output_clean \
      --points     /hy-tmp/exported_ply/splat2.ply \
      --dataparser /hy-tmp/outputs/nerfstudio_data/splatfacto/2026-09-12_113058/dataparser_transforms.json \
      --diag
去掉 --diag 写出带 instance_id 的点云。


v11 的增量修正：
  - 按每帧fl_x/fl_y/cx/cy、k1/k2/k3/p1/p2投影，涵盖你原始COLMAP的SIMPLE_RADIAL。
  - 三维投票、诊断叠图和可选几何搜索均使用同一逐帧投影公式。
  - 明确指定的--dataparser必须是该文件，不再选全局mtime最新文件。
  - 原有的坐标模式、z-buffer和投票阈值默认值保持不变。

v10-fast 运行速度优化：
  - 默认【不做穷举坐标搜索】，直接使用已经验证过的几何：
      mode=inv, axis=xz-y, k=1.0, sign=(1,-1,-1)
  - 只有显式加 --auto-search 才重新搜索。
  - 自动搜索的 score 改成稀疏像素索引，不再为每个候选创建 6000x4000 的 pm 大图。
  - probe mask 的前景像素数预先缓存，不再每个候选重复扫描整幅 24MP 标签图。
  - 自动搜索结果可写入/读取 geometry cache，后续直接复用。

对你当前 6000x4000、187 点、29 帧的数据，耗时瓶颈几乎完全在旧版穷举搜索，
最终 29 帧投票本身非常轻。
"""
import argparse, json, os, glob, re, itertools
from pathlib import Path
import numpy as np
import cv2
from plyfile import PlyData, PlyElement


def last_int(s):
    m = re.findall(r"\d+", s)
    return int(m[-1]) if m else None


def find_dp(hint):
    cands = []
    if hint and os.path.isfile(hint):
        cands.append(hint)
    roots = []
    if hint:
        roots.append(os.path.dirname(hint) if os.path.isfile(hint) else hint)
    roots += ["/hy-tmp", os.path.expanduser("~"), "."]
    for r in roots:
        cands += glob.glob(os.path.join(r, "**", "dataparser_transforms.json"), recursive=True)
    cands = [c for c in dict.fromkeys(cands) if os.path.isfile(c)]
    return max(cands, key=os.path.getmtime) if cands else None




def frame_intrinsics(fr, meta):
    """Resolve this image's calibration instead of reusing frame 0.
    Distortion is OpenCV Brown-Conrady; matches the SIMPLE_RADIAL -> OPENCV
    representation used in this user's transforms.json.
    """
    def val(key, fallback=None):
        value = fr.get(key, meta.get(key, fallback))
        return value if value is not None else fallback

    model=str(val("camera_model", "OPENCV")).upper()
    if model not in ("OPENCV", "PINHOLE", "SIMPLE_PINHOLE", "SIMPLE_RADIAL"):
        raise ValueError("相机模型 %s 暂不支持，不能直接套用普通径向畸变" % model)
    if abs(float(val("k4", 0))) > 1e-12:
        raise ValueError("检测到非零k4参数，当前脚本尚未实现此类畸变模型")

    width = int(val("w", 0))
    height = int(val("h", 0))
    if width <= 0 or height <= 0:
        raise ValueError("某一帧缺少相机原始宽高 w/h")
    required=("fl_x","fl_y","cx","cy")
    values=[]
    for key in required:
        entry=val(key)
        if entry is None:
            raise ValueError("某一帧缺少相机内参: "+key)
        values.append(float(entry))
    fx,fy,cx,cy=values
    if fx<=0 or fy<=0:
        raise ValueError("某一帧焦距 <= 0")
    ks=tuple(float(val(k,0)) for k in ("k1","k2","k3","p1","p2"))
    if not np.isfinite([fx,fy,cx,cy,*ks]).all():
        raise ValueError("相机内参存在NaN/Inf")
    return (width,height,fx,fy,cx,cy,*ks)


def project_per_frame(pc, sx, sy, sz, calib, W, H):
    """Project to a specific label's W x H pixels.

    The caller supplies camera-space points in the v10 geometry convention;
    sx/sy/sz preserve its previously validated axis/sign settings.
    """
    tw,th,fx,fy,cx,cy,k1,k2,k3,p1,p2=calib
    if abs(W*th-H*tw) > 0.005 * W*th:
        raise ValueError(
            "label分辨率比例与当前帧相机比例不一致：label=%sx%s, 相机=%sx%s"
            % (W,H,tw,th)
        )
    d=pc[:,2]*sz
    safe_d=np.where(np.abs(d)>1e-9,d,1e-9)
    x=pc[:,0]*sx/safe_d
    y=pc[:,1]*sy/safe_d
    with np.errstate(over="ignore",invalid="ignore"):
        r2=x*x+y*y
        radial=1.0+k1*r2+k2*r2*r2+k3*r2*r2*r2
        xd=x*radial+2.0*p1*x*y+p2*(r2+2*x*x)
        yd=y*radial+p1*(r2+2*y*y)+2.0*p2*x*y
        u=(fx*xd+cx)*W/tw
        v=(fy*yd+cy)*H/th
    finite=np.isfinite(u)&np.isfinite(v)&np.isfinite(d)
    u=np.where(finite,u,-1.0)
    v=np.where(finite,v,-1.0)
    return u, v, d, finite

def group24():
    G = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product([1, -1], repeat=3):
            M = np.zeros((3, 3))
            for i, (j, sg) in enumerate(zip(perm, signs)):
                M[i, j] = sg
            if int(round(np.linalg.det(M))) == 1:
                G.append((M, perm, signs))
    return G


def gdesc(perm, signs):
    ax = "xyz"
    return "".join(("-" if signs[i] < 0 else "") + ax[perm[i]] for i in range(3))


G24 = group24()


def zbuffer_visible(depth, lu, lv, valid, H, W,
                    radius=1, rel_tol=0.03, abs_tol=0.0):
    """
    用点云自身构建简化 z-buffer。
    只有接近当前像素/邻域最前表面的点才视为可见。
    """
    visible = np.zeros(len(depth), dtype=bool)
    idx = np.where(valid)[0]
    if len(idx) == 0:
        return visible

    z = depth[idx].astype(np.float32, copy=False)
    x = lu[idx]
    y = lv[idx]

    zflat = np.full(H * W, np.inf, dtype=np.float32)
    np.minimum.at(zflat, y * W + x, z)
    zmap = zflat.reshape(H, W)

    if radius > 0:
        finite = np.isfinite(zmap)
        if np.any(finite):
            fill = max(1.0, float(zmap[finite].max())) * 1000.0 + 1.0
        else:
            fill = 1e9
        work = np.where(finite, zmap, fill).astype(np.float32)
        ksz = 2 * int(radius) + 1
        local_min = cv2.erode(
            work,
            np.ones((ksz, ksz), np.uint8),
            borderType=cv2.BORDER_CONSTANT,
            borderValue=fill
        )
    else:
        local_min = zmap

    z0 = local_min[y, x]
    tol = float(abs_tol) + float(rel_tol) * np.maximum(z0, 1e-6)
    ok = z <= (z0 + tol)
    visible[idx[ok]] = True
    return visible


def erode_instance_labels(lab, erode_px=0, min_keep_ratio=0.20, min_keep_pixels=20):
    """
    对每个实例 ID 分别轻度腐蚀，只保留更可靠的叶片内部区域。
    目的：减少叶片边界、叶基/茎秆交界处因 1~2 像素投影误差产生的假叶片票。

    若某个侧视叶片很薄，腐蚀后剩余过少，则自动退回原 mask，避免把真叶整片擦掉。
    """
    erode_px = int(erode_px)
    if erode_px <= 0:
        return lab

    out = np.zeros_like(lab)
    ids = [int(v) for v in np.unique(lab) if int(v) > 0]
    k = 2 * erode_px + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))

    for oid in ids:
        m = (lab == oid).astype(np.uint8)
        area0 = int(m.sum())
        if area0 == 0:
            continue

        er = cv2.erode(m, kernel, iterations=1)
        area1 = int(er.sum())

        # 侧视/极薄叶片保护：腐蚀破坏太严重时退回原 mask
        if area1 < min_keep_pixels or area1 < min_keep_ratio * area0:
            use = m.astype(bool)
        else:
            use = er.astype(bool)

        out[use] = oid

    return out


def sample_labels_consistent(lab, xs, ys, radius=0, majority=0.67, min_neighbors=2):
    """
    更保守的标签采样：
      1) 中心像素有非零 ID -> 直接使用；
      2) 中心为背景且 radius>0 -> 在邻域统计非零 ID；
      3) 只有某个 ID 在非零邻居中占比达到 majority，且至少有 min_neighbors 个像素，
         才回填该 ID；否则保持 0（宁可不投票，也不串叶）。

    这替代 v8 的“按距离遍历，遇到第一个非零标签就拿走”。
    """
    ids = lab[ys, xs].astype(np.int32, copy=True)
    radius = int(radius)

    if radius <= 0:
        return ids

    missing_idx = np.where(ids == 0)[0]
    if len(missing_idx) == 0:
        return ids

    H, W = lab.shape[:2]

    for ii in missing_idx:
        x = int(xs[ii])
        y = int(ys[ii])

        x1 = max(0, x - radius)
        x2 = min(W, x + radius + 1)
        y1 = max(0, y - radius)
        y2 = min(H, y + radius + 1)

        vals = lab[y1:y2, x1:x2].reshape(-1)
        vals = vals[vals > 0]

        if len(vals) < int(min_neighbors):
            continue

        uniq, cnt = np.unique(vals, return_counts=True)
        j = int(np.argmax(cnt))
        best_id = int(uniq[j])
        best_count = int(cnt[j])

        if best_count / max(len(vals), 1) >= float(majority):
            ids[ii] = best_id

    return ids



def _estimate_neighbor_spacing(points, k=8):
    """Return a robust global point spacing without changing the point cloud."""
    if len(points) < 2:
        return 0.0
    try:
        from scipy.spatial import cKDTree
    except ImportError as exc:
        raise RuntimeError(
            "启用--cluster-clean需要scipy，请在nerfstudio环境安装: "
            "python -m pip install scipy"
        ) from exc
    tree = cKDTree(np.asarray(points, dtype=np.float64))
    kk = min(max(2, int(k) + 1), len(points))
    distances, _ = tree.query(np.asarray(points, dtype=np.float64), k=kk)
    # Use the closest non-self distance. A median is robust to sparse outliers.
    nearest = np.asarray(distances)[:, 1]
    nearest = nearest[np.isfinite(nearest) & (nearest > 0)]
    if not len(nearest):
        return 0.0
    return float(np.median(nearest))


def _connected_components_radius(points, radius):
    """Connected components of a radius graph, implemented with cKDTree."""
    from scipy.spatial import cKDTree
    n = len(points)
    parent = np.arange(n, dtype=np.int32)
    rank = np.zeros(n, dtype=np.int8)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = int(parent[x])
        return x

    def union(x, y):
        rx, ry = find(int(x)), find(int(y))
        if rx == ry:
            return
        if rank[rx] < rank[ry]:
            rx, ry = ry, rx
        parent[ry] = rx
        if rank[rx] == rank[ry]:
            rank[rx] += 1

    tree = cKDTree(np.asarray(points, dtype=np.float64))
    for i, j in tree.query_pairs(float(radius)):
        union(i, j)
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return [np.asarray(v, dtype=np.int64) for v in groups.values()]


def _minimum_component_gap(points_a, points_b):
    from scipy.spatial import cKDTree
    if len(points_a) == 0 or len(points_b) == 0:
        return float("inf")
    tree = cKDTree(np.asarray(points_b, dtype=np.float64))
    distances, _ = tree.query(np.asarray(points_a, dtype=np.float64), k=1)
    return float(np.min(distances))


def clean_instance_clusters(points, instance_ids, support, confidence, visible_count, args):
    """Remove only small, spatially distant components within each instance ID.

    Large separated components are retained and marked ambiguous in the JSON;
    --cluster-largest-only is an explicit stricter mode.
    """
    if not args.cluster_clean:
        return instance_ids, {"enabled": False}
    spacing = _estimate_neighbor_spacing(points, args.cluster_k)
    if spacing <= 0:
        return instance_ids, {"enabled": True, "spacing": spacing, "instances": {}}
    radius = spacing * float(args.cluster_distance_factor)
    merge_gap = spacing * float(args.cluster_merge_factor)
    cleaned = instance_ids.copy()
    stats = {
        "enabled": True,
        "spacing": spacing,
        "component_radius": radius,
        "merge_gap": merge_gap,
        "distance_factor": float(args.cluster_distance_factor),
        "merge_factor": float(args.cluster_merge_factor),
        "min_cluster_points": int(args.min_cluster_points),
        "min_cluster_ratio": float(args.min_cluster_ratio),
        "largest_only": bool(args.cluster_largest_only),
        "instances": {},
    }
    for oid in sorted(int(x) for x in np.unique(instance_ids) if int(x) > 0):
        global_idx = np.flatnonzero(instance_ids == oid)
        if len(global_idx) == 0:
            continue
        comps_local = _connected_components_radius(points[global_idx], radius)
        comps = [global_idx[c] for c in comps_local]
        comps.sort(key=len, reverse=True)
        main = comps[0]
        item = {"point_count": int(len(global_idx)), "components": []}
        for rank, comp in enumerate(comps):
            gap = 0.0 if rank == 0 else _minimum_component_gap(points[comp], points[main])
            ratio = float(len(comp) / max(len(main), 1))
            if rank == 0:
                action = "keep_main"
            elif args.cluster_largest_only:
                action = "remove_largest_only"
                cleaned[comp] = 0
            elif gap <= merge_gap:
                action = "keep_near_main"
            elif len(comp) < int(args.min_cluster_points) or ratio < float(args.min_cluster_ratio):
                action = "remove_small_far"
                cleaned[comp] = 0
            else:
                action = "keep_ambiguous_large_far"
            item["components"].append({
                "rank_by_size": int(rank), "points": int(len(comp)),
                "size_ratio_to_main": ratio, "gap_to_main": float(gap),
                "centroid": np.asarray(points[comp]).mean(axis=0).round(8).tolist(),
                "action": action,
                "mean_support": float(np.mean(support[comp])) if len(comp) else 0.0,
                "mean_confidence": float(np.mean(confidence[comp])) if len(comp) else 0.0,
                "mean_visible_frames": float(np.mean(visible_count[comp])) if len(comp) else 0.0,
            })
        stats["instances"][str(oid)] = item
    return cleaned, stats

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--transforms", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--points", required=True)
    ap.add_argument("--dataparser", default=None)
    ap.add_argument("--min-votes", type=int, default=3,
                    help="常规最低票数；默认会被每个点的visible_count自适应截断")
    ap.add_argument("--fixed-min-votes", action="store_true",
                    help="恢复旧行为：严格要求每个点best_votes>=min-votes，不按可见帧数截断")
    ap.add_argument("--min-visible-frames", type=int, default=2,
                    help="点至少经过z-buffer可见多少帧才允许归属；默认2，避免单帧误命中")
    ap.add_argument("--cluster-clean", action="store_true",
                    help="投票后按每个实例ID做三维连通簇清理")
    ap.add_argument("--cluster-largest-only", action="store_true",
                    help="每个ID只保留最大三维簇；适合确认每个ID应只有一个区域时使用")
    ap.add_argument("--cluster-k", type=int, default=8,
                    help="估计点间距时的近邻数量；默认8")
    ap.add_argument("--cluster-distance-factor", type=float, default=2.5,
                    help="连通簇半径=全局近邻间距×该倍数；默认2.5")
    ap.add_argument("--cluster-merge-factor", type=float, default=3.0,
                    help="小簇距主簇小于该倍数时保留/视为断裂；默认3.0")
    ap.add_argument("--min-cluster-points", type=int, default=20,
                    help="小簇少于该点数且离主簇较远时删除；默认20")
    ap.add_argument("--min-cluster-ratio", type=float, default=0.05,
                    help="小簇点数/主簇点数低于该比例且离主簇较远时删除；默认0.05")
    ap.add_argument("--min-confidence", type=float, default=0.60,
                    help="最佳实例票数 / 全部前景票数，默认 0.60")
    ap.add_argument("--min-margin", type=int, default=1,
                    help="最佳实例票数至少比第二名多多少票")
    ap.add_argument("--min-fg-ratio", type=float, default=0.0,
                    help="前景命中帧 / 可见帧 的最低比例，默认不限制")
    ap.add_argument("--label-radius", type=int, default=0,
                    help="中心落背景时的邻域回退半径；建议精确对齐时用0")
    ap.add_argument("--label-majority", type=float, default=0.67,
                    help="邻域回退时，非零标签中同一ID至少占多少比例，默认0.67")
    ap.add_argument("--label-min-neighbors", type=int, default=2,
                    help="邻域回退至少需要多少个同类非零像素，默认2")
    ap.add_argument("--mask-erode-px", type=int, default=2,
                    help="逐实例mask向内腐蚀像素数，减少叶缘/叶基误投票；0=关闭")
    ap.add_argument("--min-support", type=float, default=0.35,
                    help="最佳实例票数/可见帧数最低比例；用于拒绝大多数视角都在背景的茎秆点")
    # --fixed-min-votes is intentionally explicit: sparse leaves should not be
    # forced to produce the same absolute number of tracks as well-observed leaves.
    ap.add_argument("--no-zbuffer", action="store_true",
                    help="关闭 z-buffer，可做对照实验")
    ap.add_argument("--zbuf-radius", type=int, default=1,
                    help="z-buffer 邻域半径，建议 0~2")
    ap.add_argument("--zbuf-rel-tol", type=float, default=0.03,
                    help="z-buffer 相对深度容差")
    ap.add_argument("--zbuf-abs-tol", type=float, default=0.0,
                    help="z-buffer 绝对深度容差")
    ap.add_argument("--frame-stride", type=int, default=1,
                    help="投票时每隔多少帧取一帧；1=全部帧")
    ap.add_argument("--diag", action="store_true")
    ap.add_argument("--probe-frames", type=int, default=5)
    ap.add_argument("--auto-search", action="store_true",
                    help="重新穷举搜索坐标关系；默认关闭，直接使用固定已知几何")
    ap.add_argument("--fixed-mode", default="inv",
                    choices=["raw", "inv", "invT", "ts"],
                    help="不开 auto-search 时使用的坐标模式，默认 inv")
    ap.add_argument("--fixed-axis", default="xz-y",
                    help="不开 auto-search 时使用的24轴朝向描述，默认 xz-y")
    ap.add_argument("--fixed-k", type=float, default=1.0,
                    help="不开 auto-search 时使用的尺度，默认1.0")
    ap.add_argument("--fixed-sx", type=int, default=1, choices=[-1, 1])
    ap.add_argument("--fixed-sy", type=int, default=-1, choices=[-1, 1])
    ap.add_argument("--fixed-sz", type=int, default=-1, choices=[-1, 1])
    ap.add_argument("--geometry-cache", default=None,
                    help="可选JSON缓存。auto-search后写入；不开auto-search时若存在则优先读取")
    ap.add_argument("--scan-points", type=int, default=2000)
    ap.add_argument("--overlay-dir", default="overlay_v10_fast")
    ap.add_argument("--out", default="instance_v10_fast_namedcolors.ply")
    a = ap.parse_args()
    if a.min_votes < 1:
        ap.error("--min-votes必须至少为1")
    if a.min_visible_frames < 1:
        ap.error("--min-visible-frames必须至少为1")
    if a.cluster_k < 1 or a.cluster_distance_factor <= 0 or a.cluster_merge_factor <= 0:
        ap.error("聚类近邻和距离倍数必须为正数")
    if a.min_cluster_points < 1 or not 0 <= a.min_cluster_ratio <= 1:
        ap.error("min-cluster-points必须为正数，min-cluster-ratio必须在[0,1]")


    meta = json.load(open(a.transforms)); frames = meta["frames"]
    labels = sorted(glob.glob(os.path.join(a.labels, "*.png")))
    if not labels:
        print("[X] 标签目录里没有 png:", a.labels); return
    im0 = cv2.imread(labels[0], cv2.IMREAD_UNCHANGED)
    lh, lw = im0.shape[:2]
    maxid = 0
    for _lp in labels:
        _im = cv2.imread(_lp, cv2.IMREAD_UNCHANGED)
        if _im is not None:
            if _im.ndim == 3:
                _im = _im[:, :, 0]
            maxid = max(maxid, int(_im.max()))
    print("[i] 相机", len(frames), "标签", len(labels), f"{lw}x{lh}", "ID上限", maxid)

    by_stem, by_int = {}, {}
    for p in labels:
        b = os.path.basename(p); stem = os.path.splitext(b)[0]
        by_stem.setdefault(stem, p)
        by_stem.setdefault(re.sub(r"_global$", "", stem, flags=re.I), p)
        k = last_int(b)
        if k is not None:
            by_int.setdefault(k, p)
    matched = []
    for fr in frames:
        stem = os.path.splitext(os.path.basename(fr.get("file_path") or ""))[0]
        base = re.sub(r"_global$", "", stem, flags=re.I)
        lp = by_stem.get(stem) or by_stem.get(base) or by_int.get(last_int(stem))
        if lp:
            matched.append((fr, lp))
    print(f"[i] 匹配 {len(matched)}/{len(frames)} (数字键)")
    if not matched:
        print("[X] 无匹配"); return

    # Validate all per-frame intrinsics before processing the cloud.
    all_calibrations = [frame_intrinsics(fr, meta) for fr in frames]
    for idx, cal in enumerate(all_calibrations):
        if idx == 0:
            print("[i] 逐帧内参示例（首帧）：尺寸=%sx%s, fx=%.3f, fy=%.3f, k1=%.6f"
                  % (cal[0],cal[1],cal[2],cal[3],cal[6]))
    fx_values=[cal[2] for cal in all_calibrations]
    k_values=[cal[6] for cal in all_calibrations]
    print("[i] 逐帧内参：%s帧，fx范围=%.3f～%.3f, k1范围=%.6f～%.6f"
          % (len(all_calibrations),min(fx_values),max(fx_values),
             min(k_values),max(k_values)))

    if a.dataparser:
        if not os.path.isfile(a.dataparser):
            raise FileNotFoundError(
                "指定的 --dataparser 文件不存在：" + str(a.dataparser))
        dpp = os.path.abspath(a.dataparser)
        print("[i] 严格使用指定 dataparser:", dpp)
    else:
        dpp = find_dp(os.path.dirname(a.transforms))
        print("[!] 未指定--dataparser，自动搜索结果：", dpp)
    T = None; s = 1.0
    if dpp:
        dp = json.load(open(dpp)); T = np.array(dp["transform"], float)
        s = float(dp.get("scale", 1.0))
        print("[i] dataparser scale=", round(s, 6))

    v = PlyData.read(a.points)["vertex"].data
    P_raw = np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float64)
    print("[i] 点数", len(P_raw), " raw 中心",
          (0.5*(P_raw.min(0)+P_raw.max(0))).round(3),
          " 尺寸", (P_raw.max(0)-P_raw.min(0)).round(3))

    if len(P_raw) < 1000 and max(lw, lh) >= 2000 and not a.no_zbuffer and a.zbuf_radius <= 1:
        print("[!] 警告: 点云很稀疏且标签分辨率很高，zbuf-radius=1 可能几乎不起遮挡作用。")
        print("    建议额外测试 --zbuf-radius 3~6 --zbuf-rel-tol 0.005~0.015")

    rs = np.random.RandomState(0)
    sub = rs.choice(len(P_raw), min(a.scan_points, len(P_raw)), replace=False)
    Psub = P_raw[sub]

    probe = matched[::max(1, len(matched)//a.probe_frames)][:a.probe_frames]
    pd = []
    for fr, lp in probe:
        lab = cv2.imread(lp, cv2.IMREAD_UNCHANGED)
        H, W = lab.shape[:2]
        fgmask = (lab > 0)
        # v10-fast: 前景像素总数只计算一次，旧版会在每个候选里反复扫描6000x4000整图
        fg_total = int(np.count_nonzero(fgmask))
        pd.append((np.array(fr["transform_matrix"], float), fgmask, fg_total,
                   W, H, frame_intrinsics(fr, meta)))

    def score(Pc, sx, sy, sz):
        """
        v10-fast 稀疏评分。

        旧版最慢的两件事：
          1) 每个候选、每个probe帧都创建 pm = zeros(H,W)，6000x4000就是2400万bool；
          2) 每个候选都 fgmask.sum()，反复完整扫描2400万像素。

        现在只处理真正投影到图像里的那几十/几百个点：
          - 用 unique(y*W+x) 去除落到同一像素的重复投影；
          - 直接 fgmask.ravel()[pix] 判断是否命中；
          - fg_total 在probe准备阶段已缓存。
        因此复杂度从“候选数 × 2400万像素”降到“候选数 × 点数”。
        """
        inter = 0
        psum = 0
        um = 0
        xs_all = []
        ys_all = []

        for c2w, fgmask, fg_total, W, H, calib in pd:
            pc = (Pc - c2w[:3, 3]) @ c2w[:3, :3]
            uu_px, vv_px, d, finite = project_per_frame(
                pc, sx, sy, sz, calib, W, H)
            # Block invalid/out-of-frame coordinates BEFORE converting to int.
            m = (finite & (d > 0) &
                 (uu_px >= 0) & (uu_px < W) &
                 (vv_px >= 0) & (vv_px < H))
            lu = np.rint(uu_px).astype(np.int64)
            lv = np.rint(vv_px).astype(np.int64)
            m &= ((lu >= 0) & (lu < W) & (lv >= 0) & (lv < H))
            u = uu_px / W
            vv = vv_px / H

            um += fg_total

            if not np.any(m):
                continue

            # 每个图像像素只计一次，等价于旧版 pm[lv,lu]=True 的行为
            pix = np.unique(lv[m] * W + lu[m])
            psum += int(len(pix))

            fg_flat = fgmask.reshape(-1)
            inter += int(np.count_nonzero(fg_flat[pix]))

            xs_all.append(u[m])
            ys_all.append(vv[m])

        if psum == 0 or um == 0 or not xs_all:
            return -1.0, 0.0, 0.0, 0.0, 0.0

        prec = inter / psum
        rec = inter / um
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0

        uu = np.concatenate(xs_all)
        vv = np.concatenate(ys_all)
        inb = psum / (len(Pc) * len(pd))

        return (
            f1,
            prec,
            inb,
            float(uu.max() - uu.min()),
            float(vv.max() - vv.min())
        )

    modes = {"raw": lambda P: P}
    if T is not None:
        R, t = T[:3, :3], T[:3, 3]
        modes["inv"] = lambda P: (P/s - t) @ R
        modes["invT"] = lambda P: (P/s - t) @ R.T
        modes["ts"] = lambda P: ((P - t)/s) @ R

    ks = sorted(set(
        list(np.logspace(np.log10(0.02), np.log10(50), 10)) + [1.0]
    ))
    signs = [
        (sx_, sy_, sz_)
        for sx_ in (1, -1)
        for sy_ in (1, -1)
        for sz_ in (1, -1)
    ]

    def axis_matrix_from_desc(desc):
        for MM, perm, sgn in G24:
            if gdesc(perm, sgn) == desc:
                return MM
        raise ValueError(
            f"未知 fixed-axis={desc}。可用值: "
            + ", ".join(sorted(gdesc(p, s) for _, p, s in G24))
        )

    cache_data = None
    if a.geometry_cache and os.path.isfile(a.geometry_cache):
        try:
            with open(a.geometry_cache, "r", encoding="utf-8") as f:
                cache_data = json.load(f)
        except Exception as e:
            print("[!] geometry cache读取失败:", e)

    if (not a.auto_search) and cache_data:
        mn = str(cache_data["mode"])
        gd = str(cache_data["axis"])
        k = float(cache_data["k"])
        sx = int(cache_data["sx"])
        sy = int(cache_data["sy"])
        sz = int(cache_data["sz"])
        print(
            f"[i] 跳过自动搜索，读取 geometry cache: "
            f"{mn} + {gd} + k={k:.6f} + sign=({sx},{sy},{sz})"
        )

    elif not a.auto_search:
        mn = a.fixed_mode
        gd = a.fixed_axis
        k = float(a.fixed_k)
        sx = int(a.fixed_sx)
        sy = int(a.fixed_sy)
        sz = int(a.fixed_sz)

        if mn not in modes:
            raise ValueError(
                f"fixed-mode={mn} 需要 dataparser transform，但当前不可用"
            )

        print("\n[i] ===== FAST MODE：跳过穷举坐标搜索 =====")
        print(
            f"[i] 使用固定几何: 变换={mn}, 轴朝向={gd}, "
            f"k={k:.6f}, 符号=({sx},{sy},{sz})"
        )
        print("[i] 如需对新数据重新搜索，请显式添加 --auto-search")

    else:
        print("\n[i] ===== AUTO SEARCH：稀疏快速评分 =====")
        print("[i] 搜索空间仍保持 mode × 24轴 × k × sign，")
        print("[i] 但不再创建6000x4000临时pm，也不重复扫描整幅mask。\n")

        results = []
        n_candidates = 0

        for mn0, fn in modes.items():
            base = fn(Psub)

            for MM, perm, sgn in G24:
                gd0 = gdesc(perm, sgn)

                for k0 in ks:
                    Pc = (MM @ (base * k0).T).T

                    for sx0, sy0, sz0 in signs:
                        n_candidates += 1
                        f1, prec, inb, spx, spy = score(
                            Pc, sx0, sy0, sz0
                        )

                        if inb >= 0.02 and spx >= 0.15 and spy >= 0.15:
                            results.append((
                                f1, prec, inb, spx, spy,
                                mn0, gd0, k0, sx0, sy0, sz0
                            ))

        print(f"[i] 已评估候选 {n_candidates} 个，有效 {len(results)} 个")

        if not results:
            print(
                "[X] 无有效候选（全部坍缩/出画）。"
                "请检查点云与相机是否同一场景。"
            )
            return

        results.sort(key=lambda r: r[0], reverse=True)

        print(
            f"{'F1':>7}{'精度':>7}{'内点率':>7}"
            f"{'跨度x/y':>12}  变换      轴朝向    k       符号"
        )

        for r in results[:12]:
            (
                f1_, prec_, inb_, spx_, spy_,
                mn_, gd_, k_, sx_, sy_, sz_
            ) = r

            print(
                f"{f1_*100:>6.2f}%{prec_*100:>6.2f}%"
                f"{inb_*100:>6.1f}%{spx_:>5.2f}/{spy_:<5.2f}  "
                f"{mn_:<8}{gd_:<8}{k_:<8.3f}"
                f"({sx_},{sy_},{sz_})"
            )

        best = results[0]

        # 仅细化top-3尺度；由于score已经很轻，这一步通常很快
        for r in results[:3]:
            (
                _, _, _, _, _,
                mn0, gd0, k0, sx0, sy0, sz0
            ) = r

            MM = axis_matrix_from_desc(gd0)
            base = modes[mn0](Psub)

            for k1 in np.linspace(k0 * 0.5, k0 * 1.8, 17):
                Pc = (MM @ (base * k1).T).T
                f1, prec, inb, spx, spy = score(
                    Pc, sx0, sy0, sz0
                )

                if (
                    f1 > best[0]
                    and inb >= 0.02
                    and spx >= 0.15
                    and spy >= 0.15
                ):
                    best = (
                        f1, prec, inb, spx, spy,
                        mn0, gd0, k1, sx0, sy0, sz0
                    )

        (
            f1, prec, inb, spx, spy,
            mn, gd, k, sx, sy, sz
        ) = best

        print(
            f"\n[i] ==== 择优: 变换={mn} 轴朝向={gd} "
            f"k={k:.3f} 符号=({sx},{sy},{sz}) "
            f"F1={f1*100:.2f}% 精度={prec*100:.2f}% ===="
        )

        if a.geometry_cache:
            os.makedirs(
                os.path.dirname(os.path.abspath(a.geometry_cache)),
                exist_ok=True
            )
            with open(a.geometry_cache, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "mode": mn,
                        "axis": gd,
                        "k": float(k),
                        "sx": int(sx),
                        "sy": int(sy),
                        "sz": int(sz),
                    },
                    f,
                    indent=2,
                    ensure_ascii=False
                )
            print("[i] geometry cache已写:", a.geometry_cache)

    M = axis_matrix_from_desc(gd)
    pts = (M @ (modes[mn](P_raw) * k).T).T

    # ============================================================
    # v8：前景-only 投票 + 可见性过滤
    # ============================================================
    V = np.zeros((len(pts), maxid + 1), np.uint16)
    visible_count = np.zeros(len(pts), np.uint16)
    inframe_count = np.zeros(len(pts), np.uint16)
    fg_count = np.zeros(len(pts), np.uint16)

    vote_frames = matched[::max(1, a.frame_stride)]
    print(f"[i] 投票帧 {len(vote_frames)}/{len(matched)} "
          f"(frame-stride={max(1, a.frame_stride)})")
    print(f"[i] z-buffer={'OFF' if a.no_zbuffer else 'ON'} "
          f"radius={a.zbuf_radius}, rel_tol={a.zbuf_rel_tol}")
    print(f"[i] label-radius={a.label_radius}, majority={a.label_majority}, "
          f"mask-erode={a.mask_erode_px}px")
    print(f"[i] min-support={a.min_support} "
          f"(best leaf votes / visible frames)")

    for fi, (fr, lp) in enumerate(vote_frames, start=1):
        lab = cv2.imread(lp, cv2.IMREAD_UNCHANGED)
        if lab is None:
            continue
        if lab.ndim == 3:
            lab = lab[:, :, 0]
        H, W = lab.shape[:2]

        # v9: 只让更可靠的叶片内部像素参与投票，减少叶基/茎秆交界处误投票
        vote_lab = erode_instance_labels(
            lab,
            erode_px=max(0, a.mask_erode_px)
        )

        c2w = np.array(fr["transform_matrix"], float)
        pc = (pts - c2w[:3, 3]) @ c2w[:3, :3]
        calib = frame_intrinsics(fr, meta)
        u,v,d,finite = project_per_frame(pc,sx,sy,sz,calib,W,H)
        lu = np.rint(u).astype(np.int64)
        lv = np.rint(v).astype(np.int64)
        inb = ((d > 0) & finite & (lu >= 0) & (lu < W) &
               (lv >= 0) & (lv < H))

        idx_in = np.where(inb)[0]
        if len(idx_in) == 0:
            continue
        inframe_count[idx_in] += 1

        if a.no_zbuffer:
            vis = inb
        else:
            vis = zbuffer_visible(
                d, lu, lv, inb, H, W,
                radius=max(0, a.zbuf_radius),
                rel_tol=max(0.0, a.zbuf_rel_tol),
                abs_tol=max(0.0, a.zbuf_abs_tol)
            )

        idx = np.where(vis)[0]
        if len(idx) == 0:
            continue
        visible_count[idx] += 1

        ids = sample_labels_consistent(
            vote_lab,
            lu[idx],
            lv[idx],
            radius=max(0, a.label_radius),
            majority=float(np.clip(a.label_majority, 0.0, 1.0)),
            min_neighbors=max(1, a.label_min_neighbors)
        )

        # 关键：背景 0 不投票。只允许 1..maxid 的实例票进入 V。
        fg = (ids > 0) & (ids <= maxid)
        if np.any(fg):
            idx_fg = idx[fg]
            ids_fg = ids[fg]
            fg_count[idx_fg] += 1
            np.add.at(V, (idx_fg, ids_fg), 1)

        if fi % 20 == 0 or fi == len(vote_frames):
            print(f"    已融合 {fi}/{len(vote_frames)} 帧")

    if maxid < 1:
        print("[X] 没有非零实例 ID"); return

    Vf = V[:, 1:]
    best_rel = np.argmax(Vf, axis=1)
    best_id = best_rel + 1
    rr = np.arange(len(pts))
    best_votes = Vf[rr, best_rel].astype(np.int32)

    if maxid >= 2:
        top2 = np.partition(
            Vf.astype(np.int32),
            kth=maxid - 2,
            axis=1
        )[:, -2:]
        second_votes = np.min(top2, axis=1)
    else:
        second_votes = np.zeros(len(pts), np.int32)

    total_fg_votes = Vf.sum(axis=1).astype(np.int32)
    confidence = best_votes / np.maximum(total_fg_votes, 1)
    margin = best_votes - second_votes
    visible_den = np.maximum(visible_count.astype(np.int32), 1)
    fg_ratio = total_fg_votes / visible_den

    # v9关键：背景不参与“竞争ID”，但背景帧必须参与“是否像叶片”的判定。
    # stem/non-leaf 点通常只在少数视角误投到叶片，大部分可见帧仍落背景。
    # support 直接衡量：所有可见帧中，有多少比例支持最终这个叶片ID。
    # 注意：这已经按“每个3D点自己的可见帧数”归一化，不要求每片叶子有相同tracks。
    support = best_votes / visible_den
    # 稀疏叶片的点可能只在少数视角中可见。固定要求min_votes=3/5
    # 会把“所有可见帧都正确”的点误删，因此默认按该点visible_count截断。
    # --fixed-min-votes可用于严格旧行为对照实验。
    if a.fixed_min_votes:
        required_votes = np.full(len(pts), int(a.min_votes), dtype=np.int32)
    else:
        required_votes = np.minimum(
            np.full(len(pts), int(a.min_votes), dtype=np.int32),
            visible_den
        )
    background_ratio = np.maximum(
        visible_count.astype(np.int32) - total_fg_votes,
        0
    ) / visible_den

    accept = (
        (visible_count >= a.min_visible_frames) &
        (best_votes >= required_votes) &
        (confidence >= a.min_confidence) &
        (margin >= a.min_margin) &
        (fg_ratio >= a.min_fg_ratio) &
        (support >= a.min_support)
    )
    inst = np.where(accept, best_id, 0).astype(np.int32)

    cluster_stats = {"enabled": False}
    if a.cluster_clean:
        print("[i] ===== 三维实例聚类清理 =====")
        inst, cluster_stats = clean_instance_clusters(
            pts, inst, support, confidence, visible_count, a
        )
        removed = sum(
            1 for item in cluster_stats.get("instances", {}).values()
            for component in item.get("components", [])
            if component["action"].startswith("remove_")
        )
        print(f"[i] 聚类后保留点 {int((inst>0).sum())}/{len(pts)}，删除簇 {removed}")
        stats_path = str(Path(a.out).with_suffix(".cluster_stats.json"))
        with open(stats_path, "w", encoding="utf-8") as f:
            json.dump(cluster_stats, f, ensure_ascii=False, indent=2)
        print("[i] 聚类统计:", stats_path)

    print(f"[i] 进过画面的点 {int((inframe_count>0).sum())}/{len(pts)} "
          f"({(inframe_count>0).mean()*100:.2f}%)")
    print(f"[i] z-buffer后可见的点 {int((visible_count>0).sum())}/{len(pts)} "
          f"({(visible_count>0).mean()*100:.2f}%)")
    print(f"[i] 至少命中过1次前景mask {int((total_fg_votes>0).sum())}/{len(pts)} "
          f"({(total_fg_votes>0).mean()*100:.2f}%)")
    print(f"[i] 最终归属实例的点 {int((inst>0).sum())}/{len(pts)} "
          f"({(inst>0).mean()*100:.2f}%)")
    vote_mode = "固定" if a.fixed_min_votes else "自适应min(min-votes, visible_count)"
    print(f"    阈值: min-votes={a.min_votes} ({vote_mode}), "
          f"min-visible-frames>={a.min_visible_frames}, "
          f"confidence>={a.min_confidence}, "
          f"margin>={a.min_margin}, fg-ratio>={a.min_fg_ratio}, "
          f"support>={a.min_support}")

    print("[i] 拒绝原因（条件可重叠）:")
    print(f"    可见帧不足 : {int((visible_count < a.min_visible_frames).sum())}")
    print(f"    votes不足 : {int((best_votes < required_votes).sum())}")
    print(f"    confidence不足 : {int((confidence < a.min_confidence).sum())}")
    print(f"    margin不足 : {int((margin < a.min_margin).sum())}")
    print(f"    fg-ratio不足 : {int((fg_ratio < a.min_fg_ratio).sum())}")
    print(f"    support不足 : {int((support < a.min_support).sum())}")

    print("[i] 每个 ID 的 3D 点数 / 平均最佳票数 / 平均confidence:")
    for j in range(1, maxid + 1):
        mj = (inst == j)
        c = int(mj.sum())
        if c:
            print(f"    ID {j:3d}: {c:8d} 点, "
                  f"votes={best_votes[mj].mean():.2f}, "
                  f"conf={confidence[mj].mean():.3f}, "
                  f"fg-ratio={fg_ratio[mj].mean():.3f}, "
                  f"support={support[mj].mean():.3f}, "
                  f"bg-ratio={background_ratio[mj].mean():.3f}")
        else:
            print(f"    ID {j:3d}:        0 点")


    os.makedirs(a.overlay_dir, exist_ok=True)
    for i, (fr, lp) in enumerate(matched[::max(1, len(matched)//4)][:4]):
        lab = cv2.imread(lp, cv2.IMREAD_UNCHANGED); H, W = lab.shape[:2]
        vis = np.zeros((H, W, 3), np.uint8)
        vis[..., 1] = np.clip(lab.astype(np.int32)*40, 0, 255).astype(np.uint8)
        c2w = np.array(fr["transform_matrix"], float)
        pc = (pts - c2w[:3, 3]) @ c2w[:3, :3]
        calib = frame_intrinsics(fr, meta)
        u,v,d,finite = project_per_frame(pc,sx,sy,sz,calib,W,H)
        lu = np.rint(u).astype(np.int64); lv = np.rint(v).astype(np.int64)
        m = finite & (d > 0) & (lu >= 0) & (lu < W) & (lv >= 0) & (lv < H)
        if not a.no_zbuffer:
            m = zbuffer_visible(
                d, lu, lv, m, H, W,
                radius=max(0, a.zbuf_radius),
                rel_tol=max(0.0, a.zbuf_rel_tol),
                abs_tol=max(0.0, a.zbuf_abs_tol)
            )
        vis[lv[m], lu[m]] = (0, 0, 255)
        cv2.imwrite(os.path.join(a.overlay_dir, f"ov_{i:02d}.png"), vis)
    print(f"[i] 叠图: {a.overlay_dir}/ov_00..03.png (绿=掩膜, 红=投影点; 红压绿=对齐)")

    if a.diag:
        print("[i] 诊断模式，未写文件。"); return

    # 使用固定的经典鲜艳颜色，而不是随机色，便于肉眼辨认和终端核对。
    # 调色板顺序：红、黄、蓝、绿、青、品红、紫、橙、亮粉、黄绿、天蓝、深橙
    named_palette = [
        ("Red",        (255,   0,   0)),
        ("Yellow",     (255, 255,   0)),
        ("Blue",       (  0,   0, 255)),
        ("Green",      (  0, 255,   0)),
        ("Cyan",       (  0, 255, 255)),
        ("Magenta",    (255,   0, 255)),
        ("Purple",     (128,   0, 255)),
        ("Orange",     (255, 165,   0)),
        ("HotPink",    (255,  20, 147)),
        ("Lime",       (173, 255,  47)),
        ("SkyBlue",    (  0, 191, 255)),
        ("DarkOrange", (255, 140,   0)),
    ]

    cols = np.zeros((len(pts), 3), np.uint8)
    cols[inst == 0] = (60, 60, 60)

    # 保存每个实例 ID 实际分配到的颜色名和 RGB，便于终端打印和后续核对。
    id_colors = {0: ("Gray", (60, 60, 60))}

    for j in range(1, maxid + 1):
        color_name, rgb = named_palette[(j - 1) % len(named_palette)]
        color = np.array(rgb, dtype=np.uint8)
        cols[inst == j] = color
        id_colors[j] = (color_name, tuple(int(v) for v in color))

    # ------------------------------------------------------------
    # 终端打印 ID -> 颜色名 -> RGB -> HEX -> 点数 对照表
    # ------------------------------------------------------------
    print("[i] ===== 实例 ID / 点云颜色对照表 =====")
    for j in range(0, maxid + 1):
        color_name, rgb = id_colors[j]
        hex_color = "#{:02X}{:02X}{:02X}".format(*rgb)
        point_count = int((inst == j).sum())

        if j == 0:
            name = "未分配/非叶片"
        else:
            name = f"Leaf ID {j}"

        print(
            f"    ID {j:3d} ({name:<12}) "
            f"Color={color_name:<10} "
            f"RGB=({rgb[0]:3d}, {rgb[1]:3d}, {rgb[2]:3d})  "
            f"HEX={hex_color}  点数={point_count}"
        )
    print("[i] ====================================")

    out = np.zeros(len(pts), dtype=[
        ("x", "f4"), ("y", "f4"), ("z", "f4"),
        ("red", "u1"), ("green", "u1"), ("blue", "u1"),
        ("instance_id", "i4"),
        ("best_votes", "i4"), ("second_votes", "i4"),
        ("visible_count", "i4"), ("required_votes", "i4"), ("fg_count", "i4"),
        ("confidence", "f4"), ("fg_ratio", "f4"),
        ("support", "f4"), ("background_ratio", "f4")
    ])
    out["x"], out["y"], out["z"] = pts[:, 0], pts[:, 1], pts[:, 2]
    out["red"], out["green"], out["blue"] = cols[:, 0], cols[:, 1], cols[:, 2]
    out["instance_id"] = inst
    out["best_votes"] = best_votes
    out["second_votes"] = second_votes
    out["visible_count"] = visible_count.astype(np.int32)
    out["required_votes"] = required_votes.astype(np.int32)
    out["fg_count"] = fg_count.astype(np.int32)
    out["confidence"] = confidence.astype(np.float32)
    out["fg_ratio"] = fg_ratio.astype(np.float32)
    out["support"] = support.astype(np.float32)
    out["background_ratio"] = background_ratio.astype(np.float32)
    PlyData([PlyElement.describe(out, "vertex")]).write(a.out)
    print("[OK] 已写出", a.out)


if __name__ == "__main__":
    main()
