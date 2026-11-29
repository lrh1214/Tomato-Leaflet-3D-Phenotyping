#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
番茄叶片三维表型提取 V6（中文版）

测量定义：
1. 长度：叶基到叶尖的三维空间直线距离（不沿中脉弧长）。
2. 最大宽度：叶片横截面左右边缘之间的三维直线距离，沿叶片方向搜索最大值。
3. 叶倾角：叶基向叶尖方向一小段中脉的局部切线与水平面的夹角。

重要：
- XYZ 点云本身通常不能唯一确定真实叶基、叶尖或语义中脉。
- 建议通过 --landmarks 提供人工确认的叶基/叶尖三维坐标。
- 未提供人工端点时，程序用 PCA 两端估计，并在结果中标记“待人工核实”。
- 宽度端点是点云截面 2%/98% 分位位置的稳健估计，不保证恰好落在真实叶缘。
- 向上向量必须属于输入 PLY 的坐标系，并需要独立确认方向。


python 番茄叶片三维表型提取_V6.py `
  --input 1.ply `
  --output-dir 第一株_V6结果 `
  --calibration-id 2 `
  --calibration-length-cm 3.8 `
  --up-vector=-0.002225,-0.549507,0.835486 `
  --plot


python 番茄叶片三维表型提取_V6.py `
  --input 2.ply `
  --output-dir 第二株番茄_V6_结果 `
  --calibration-id 7 `
  --calibration-length-cm 3.9 `
  --up-vector 0.036013,-0.721785,0.691180 `
  --plot


python 番茄叶片三维表型提取_V6.py `
  --input 3.ply `
  --output-dir 第三株番茄_V6_结果 `
  --calibration-id 5 `
  --calibration-length-cm 5.4 `
  --up-vector 0.09317866,-0.73054196,0.67648073 `
  --plot


python 番茄叶片三维表型提取_V6.py `
  --input 4.ply `
  --output-dir 第四株_V6结果 `
  --calibration-id 1 `
  --calibration-length-cm 2.9 `
  --up-vector 0.04817955,-0.75826280,0.65016633 `
  --plot

python 番茄叶片三维表型提取_V6.py `
  --input 5.ply `
  --output-dir 第五株番茄_V6_结果 `
  --calibration-id 1 `
  --calibration-length-cm 4.7 `
  --up-vector=-0.04902557,-0.63858182,0.76799072 `
  --plot

python 番茄叶片三维表型提取_V6.py `
  --input 6.ply `
  --output-dir 第六株番茄_V6_结果 `
  --calibration-id 2 `
  --calibration-length-cm 4.4 `
  --up-vector=0.06189519,-0.60370369,0.79480239 `
  --plot


"""

import argparse
import csv
import json
from pathlib import Path
import numpy as np

PLY_TYPES = {
    "char":"i1","uchar":"u1","short":"i2","ushort":"u2",
    "int":"i4","uint":"u4","float":"f4","double":"f8",
    "int8":"i1","uint8":"u1","int16":"i2","uint16":"u2",
    "int32":"i4","uint32":"u4","float32":"f4","float64":"f8",
}

def read_ply(path):
    with open(path, "rb") as f:
        if f.readline().strip() != b"ply":
            raise ValueError("输入文件不是 PLY")
        fmt = n = None
        fields, element = [], None
        while True:
            line = f.readline()
            if not line:
                raise ValueError("PLY 文件头缺少 end_header")
            parts = line.decode("ascii").strip().split()
            if not parts:
                continue
            if parts[0] == "format":
                fmt = parts[1]
            elif parts[0] == "element":
                element = parts[1]
                if element == "vertex":
                    n = int(parts[2])
            elif parts[0] == "property" and element == "vertex":
                if parts[1] == "list":
                    raise ValueError("暂不支持 vertex 中的 list 属性")
                fields.append((parts[2], parts[1]))
            elif parts[0] == "end_header":
                break
        if n is None or fmt is None:
            raise ValueError("PLY 缺少 vertex 定义")
        for _, typ in fields:
            if typ not in PLY_TYPES:
                raise ValueError(f"不支持的 PLY 数据类型：{typ}")
        if fmt == "ascii":
            dtype = np.dtype([(k, PLY_TYPES[t]) for k,t in fields])
            rows = [f.readline().decode("ascii").split() for _ in range(n)]
            data = np.empty(n, dtype=dtype)
            for i,row in enumerate(rows):
                if len(row) < len(fields):
                    raise ValueError("PLY 顶点数据行不完整")
                for (k,_),v in zip(fields,row):
                    data[k][i] = v
        elif fmt in ("binary_little_endian","binary_big_endian"):
            order = "<" if fmt == "binary_little_endian" else ">"
            dtype = np.dtype([(k, order+PLY_TYPES[t]) for k,t in fields])
            data = np.fromfile(f, dtype=dtype, count=n)
            if len(data) != n:
                raise ValueError("PLY 二进制顶点数据不完整")
        else:
            raise ValueError(f"不支持的 PLY 格式：{fmt}")
    names = set(data.dtype.names or [])
    if not {"x","y","z","instance_id"}.issubset(names):
        raise ValueError("PLY 必须包含 x、y、z、instance_id 字段")
    xyz = np.column_stack([data[k] for k in ("x","y","z")]).astype(float)
    ids = data["instance_id"].astype(int)
    return xyz, ids

def unit(v):
    v = np.asarray(v, float)
    n = np.linalg.norm(v)
    if not np.isfinite(n) or n < 1e-12:
        raise ValueError("方向向量长度为零或无效")
    return v/n

def parse_vec(s):
    a = np.array([float(x) for x in s.split(",")], float)
    if a.shape != (3,) or not np.isfinite(a).all():
        raise ValueError("向量格式应为 x,y,z")
    return a

def load_landmarks(path):
    """CSV 列：instance_id,base_x,base_y,base_z,tip_x,tip_y,tip_z"""
    result = {}
    if not path:
        return result
    with open(path, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            i = int(row["instance_id"])
            base = np.array([float(row[f"base_{a}"]) for a in "xyz"])
            tip = np.array([float(row[f"tip_{a}"]) for a in "xyz"])
            if not np.isfinite(base).all() or not np.isfinite(tip).all():
                raise ValueError(f"实例 {i} 的人工端点坐标无效")
            if np.linalg.norm(tip-base) < 1e-10:
                raise ValueError(f"实例 {i} 的叶基和叶尖不能是同一点")
            result[i] = (base, tip)
    return result

def smooth_curve(curve, passes=2):
    q = np.asarray(curve, float).copy()
    for _ in range(passes):
        if len(q) > 2:
            old = q.copy()
            q[1:-1] = (old[:-2] + 2*old[1:-1] + old[2:])/4
    return q

def fit_leaf(points, base_tip=None, up=None, bins=24, min_slice=4,
             angle_fraction=0.20):
    """
    沿 base->tip 方向切片，以每片 XYZ 中位数近似叶片中心线。
    长度采用 base-tip 欧氏距离；角度用中心线前 angle_fraction 段拟合局部方向。
    """
    p = np.asarray(points, float)
    p = p[np.isfinite(p).all(axis=1)]
    result = {"点云点数": int(len(p)), "是否有效": False, "质量说明": []}
    empty = (result, np.empty((0,3)), np.empty((0,8)), None)

    if len(p) < max(30, bins*min_slice//2):
        result["质量说明"].append("点云点数不足")
        return empty

    center = np.median(p, axis=0)
    cov = np.cov((p-center).T)
    vals, vecs = np.linalg.eigh(cov)
    axis = unit(vecs[:,-1])

    if base_tip is not None:
        base, tip = [np.asarray(v,float) for v in base_tip]
        direction = unit(tip-base)
        endpoint_source = "人工指定"
    else:
        # PCA 的符号没有植物学意义；low 端仅作为候选叶基，必须核实。
        if axis[np.argmax(np.abs(axis))] < 0:
            axis = -axis
        t = (p-center) @ axis
        base = center + np.percentile(t, 1)*axis
        tip = center + np.percentile(t, 99)*axis
        direction = unit(tip-base)
        endpoint_source = "PCA自动估计（叶基/叶尖待核实）"
        result["质量说明"].append("叶基和叶尖由PCA估计，必须人工核实")

    length_raw = float(np.linalg.norm(tip-base))
    if length_raw <= 1e-10:
        result["质量说明"].append("叶基与叶尖距离无效")
        return result, np.empty((0,3)), np.empty((0,8)), None

    # 沿指定 base->tip 方向建立分段。仅用端点投影范围，减少异常点影响。
    projection = (p-base) @ direction
    full = float(np.dot(tip-base, direction))
    edges = np.linspace(0.0, full, bins+1)
    centers, groups, group_bins = [], [], []
    for i in range(bins):
        mask = (projection >= edges[i]) & (
            (projection < edges[i+1]) if i < bins-1 else (projection <= edges[i+1]))
        q = p[mask]
        if len(q) >= min_slice:
            centers.append(np.median(q, axis=0))
            groups.append(q)
            group_bins.append(i)
    if len(centers) < 5:
        result["质量说明"].append("有效横截面不足")
        return result, np.asarray(centers), np.empty((0,8)), None

    # 中心线包含真实/指定端点，方向固定为 base -> tip。
    midrib = np.vstack([base, np.asarray(centers), tip])
    midrib = smooth_curve(midrib, 2)
    midrib[0], midrib[-1] = base, tip

    # 每个有效截面计算局部横向方向，并输出左右端点。
    tangents = np.gradient(midrib, axis=0)
    width_rows = []
    for j, (q, bin_i) in enumerate(zip(groups, group_bins)):
        # 中心线索引：端点在第0位，分段中心从第1位开始
        li = j+1
        tangent = unit(tangents[li])
        residual = q - np.mean(q, axis=0)
        try:
            _, vv = np.linalg.eigh(np.cov(residual.T))
            surface_normal = vv[:,0]
            transverse_axis = np.cross(surface_normal, tangent)
            if np.linalg.norm(transverse_axis) < 1e-10:
                continue
            transverse_axis = unit(transverse_axis)
        except np.linalg.LinAlgError:
            continue
        transverse = (q-midrib[li]) @ transverse_axis
        lo, hi = np.percentile(transverse, [2,98])
        left = midrib[li] + lo*transverse_axis
        right = midrib[li] + hi*transverse_axis
        width = float(np.linalg.norm(right-left))
        width_rows.append([bin_i+1, li, width, len(q),
                           left[0],left[1],left[2],right[0],right[1],right[2]])

    if not width_rows:
        result["质量说明"].append("未找到有效宽度截面")
        return result, midrib, np.empty((0,10)), None

    widths = np.asarray(width_rows, float)
    imax = int(np.argmax(widths[:,2]))
    maxrow = widths[imax]
    width_raw = float(maxrow[2])
    angle = None
    angle_line = None
    if up is not None:
        # 以叶基到中脉前 angle_fraction 比例位置的局部中脉作线性拟合。
        arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(midrib,axis=0),axis=1))]
        target = max(float(arc[-1])*angle_fraction, 1e-8)
        sel = arc <= target
        sel[0] = True
        if sel.sum() < 3:
            sel[:min(3,len(midrib))] = True
        local = midrib[sel]
        # PCA 线性拟合局部中心线方向，再强制朝向叶尖
        lc = local.mean(axis=0)
        _, lv = np.linalg.eigh(np.cov((local-lc).T))
        v = unit(lv[:,-1])
        if np.dot(v, tip-base) < 0:
            v = -v
        u = unit(up)
        angle = float(np.degrees(np.arcsin(np.clip(abs(np.dot(v,u)),0,1))))
        angle_line = np.vstack([base, base + v*max(length_raw*0.20, 1e-6)])
    else:
        result["质量说明"].append("未提供向上向量，未计算叶倾角")

    result.update({
        "是否有效": True,
        "长度_raw": length_raw,
        "最大宽度_raw": width_raw,
        "叶倾角_deg": angle,
        "端点来源": endpoint_source,
        "叶基坐标": base.tolist(),
        "叶尖坐标": tip.tolist(),
        "最大宽度左端点": maxrow[4:7].tolist(),
        "最大宽度右端点": maxrow[7:10].tolist(),
        "最大宽度截面序号": int(maxrow[0]),
        "角度局部拟合范围比例": angle_fraction,
    })
    return result, midrib, widths, angle_line

def write_cn_csv(path, records):
    if not records:
        return
    fields = list(dict.fromkeys(k for r in records for k in r))
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in records:
            row = {}
            for k in fields:
                v = r.get(k)
                if v is None:
                    row[k] = ""
                elif isinstance(v, (float, np.floating)):
                    row[k] = f"{float(v):.4f}" if np.isfinite(v) else ""
                elif isinstance(v, (list, tuple, dict)):
                    row[k] = json.dumps(v, ensure_ascii=False)
                else:
                    row[k] = v
            w.writerow(row)

def main():
    ap = argparse.ArgumentParser(description="番茄叶片三维表型提取 V6 中文版")
    ap.add_argument("--input", required=True, help="带 instance_id 的 PLY")
    ap.add_argument("--output-dir", default="番茄叶片_V6_结果")
    ap.add_argument("--calibration-id", type=int, required=True, help="标定叶片实例编号")
    ap.add_argument("--calibration-length-cm", type=float, required=True,
                    help="标定叶片人工直线长度，厘米")
    ap.add_argument("--up-vector", required=True, help="最终 PLY 坐标系向上向量 x,y,z")
    ap.add_argument("--landmarks", help="人工端点 CSV，列：instance_id,base_x,base_y,base_z,tip_x,tip_y,tip_z")
    ap.add_argument("--bins", type=int, default=24)
    ap.add_argument("--min-slice", type=int, default=4)
    ap.add_argument("--angle-fraction", type=float, default=0.20,
                    help="从叶基沿中脉取前多少比例拟合局部方向，默认 0.20")
    ap.add_argument("--plot", action="store_true", help="输出每片叶片的三维测量标注图")
    a = ap.parse_args()

    if a.bins < 8 or a.min_slice < 3:
        ap.error("bins 至少为 8，min-slice 至少为 3")
    if a.calibration_length_cm <= 0 or not np.isfinite(a.calibration_length_cm):
        ap.error("标定长度必须为正数")
    if not (0.05 <= a.angle_fraction <= 0.5):
        ap.error("angle-fraction 建议设置在 0.05 到 0.5 之间")
    try:
        up = unit(parse_vec(a.up_vector))
    except Exception as e:
        ap.error(str(e))

    xyz, ids = read_ply(a.input)
    landmarks = load_landmarks(a.landmarks)
    leaf_ids = sorted(int(i) for i in np.unique(ids) if i > 0)
    if a.calibration_id not in leaf_ids:
        ap.error(f"标定叶片 ID={a.calibration_id} 不存在")
    out = Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    raw = {}
    for i in leaf_ids:
        raw[i] = fit_leaf(xyz[ids == i], landmarks.get(i), up,
                          a.bins, a.min_slice, a.angle_fraction)
    ref = raw[a.calibration_id][0]
    if not ref.get("是否有效"):
        ap.error("标定叶片计算失败：" + "；".join(ref["质量说明"]))
    scale = a.calibration_length_cm / ref["长度_raw"]

    summary = []
    for i in leaf_ids:
        r, midrib, widths, angle_line = raw[i]
        valid = r.get("是否有效", False)
        flags = list(r.get("质量说明", []))
        if i == a.calibration_id:
            flags.append("该叶片用于尺度标定，不是独立精度验证")
        row = {
            "叶片编号": i,
            "点云点数": r["点云点数"],
            "是否有效": "是" if valid else "否",
            "叶片长度_厘米": r["长度_raw"]*scale if valid else None,
            "最大宽度_厘米": r["最大宽度_raw"]*scale if valid else None,
            "叶倾角_度": r.get("叶倾角_deg") if valid else None,
            "叶基X": r.get("叶基坐标",[None]*3)[0] if valid else None,
            "叶基Y": r.get("叶基坐标",[None]*3)[1] if valid else None,
            "叶基Z": r.get("叶基坐标",[None]*3)[2] if valid else None,
            "叶尖X": r.get("叶尖坐标",[None]*3)[0] if valid else None,
            "叶尖Y": r.get("叶尖坐标",[None]*3)[1] if valid else None,
            "叶尖Z": r.get("叶尖坐标",[None]*3)[2] if valid else None,
            "宽度左端点": r.get("最大宽度左端点"),
            "宽度右端点": r.get("最大宽度右端点"),
            "最大宽度截面序号": r.get("最大宽度截面序号"),
            "端点来源": r.get("端点来源",""),
            "质量说明": "；".join(flags) if flags else "无",
        }
        summary.append(row)

        if len(midrib):
            write_cn_csv(out/f"叶片{i:02d}_中心线.csv",[
                {"序号":j+1,"X坐标":p[0],"Y坐标":p[1],"Z坐标":p[2]}
                for j,p in enumerate(midrib)])
        if len(widths):
            write_cn_csv(out/f"叶片{i:02d}_各截面宽度.csv",[
                {"截面序号":int(w[0]),"中心线索引":int(w[1]),
                 "宽度_原始单位":w[2],"宽度_厘米":w[2]*scale,
                 "截面点数":int(w[3]),
                 "左端X":w[4],"左端Y":w[5],"左端Z":w[6],
                 "右端X":w[7],"右端Y":w[8],"右端Z":w[9]}
                for w in widths])
        if a.plot and valid:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            p = xyz[ids == i]
            fig = plt.figure(figsize=(9,8), dpi=160)
            ax = fig.add_subplot(111, projection="3d")
            ax.scatter(p[:,0],p[:,1],p[:,2],s=3,alpha=.18,label="Leaf point cloud")
            base = np.array(r["叶基坐标"])
            tip = np.array(r["叶尖坐标"])
            # Length: straight base-tip segment
            ax.plot([base[0],tip[0]],[base[1],tip[1]],[base[2],tip[2]],
                    color="#d1495b",lw=3,label="Length: base-to-tip chord")
            ax.scatter(*base,color="#168b64",s=65,label="Leaf base")
            ax.scatter(*tip,color="#e59b2b",s=65,label="Leaf tip")
            # Estimated centerline is context for basal angle, not length
            ax.plot(midrib[:,0],midrib[:,1],midrib[:,2],"--",
                    color="#9b59b6",lw=1.5,label="Estimated midrib (angle reference)")
            left=np.array(r["最大宽度左端点"])
            right=np.array(r["最大宽度右端点"])
            ax.plot([left[0],right[0]],[left[1],right[1]],[left[2],right[2]],
                    color="#2878b5",lw=4,label="Maximum width")
            if angle_line is not None:
                ax.plot(angle_line[:,0],angle_line[:,1],angle_line[:,2],
                        color="#e67e22",lw=3,label="Basal local angle direction")
                # horizontal projection of angle line, relative to up vector
                v = angle_line[1]-angle_line[0]
                u = up
                vh = v - np.dot(v,u)*u
                h = base + vh
                ax.plot([base[0],h[0]],[base[1],h[1]],[base[2],h[2]],
                        color="#159b91",lw=2,ls=":",label="Horizontal projection")
            ax.set_title(f"Leaf ID={i}: V6 3D Measurement")
            ax.set_xlabel("X"); ax.set_ylabel("Y"); ax.set_zlabel("Z")
            ax.legend(fontsize=8)
            ax.set_box_aspect(np.maximum(np.ptp(p,axis=0),1e-5))
            fig.tight_layout()
            fig.savefig(out/f"叶片{i:02d}_V6测量示意图.png",bbox_inches="tight")
            plt.close(fig)

    write_cn_csv(out/"番茄叶片表型汇总_V6.csv", summary)
    write_cn_csv(out/"标定与坐标信息_V6.csv", [{
        "标定叶片编号": a.calibration_id,
        "人工直线长度_厘米": a.calibration_length_cm,
        "标定叶片点云直线长度_原始单位": ref["长度_raw"],
        "尺度系数_厘米每原始单位": scale,
        "向上向量X": up[0], "向上向量Y": up[1], "向上向量Z": up[2],
        "叶倾角局部取样比例": a.angle_fraction,
        "说明": "向上向量必须属于输入PLY坐标系；应独立验证真实竖直方向"
    }])
    (out/"人工端点模板.csv").write_text(
        "instance_id,base_x,base_y,base_z,tip_x,tip_y,tip_z\n",
        encoding="utf-8-sig")
    (out/"V6使用说明.txt").write_text(
        "番茄叶片三维表型提取 V6\n\n"
        "长度：叶基到叶尖的三维直线距离，不是中脉弧长。\n"
        "宽度：搜索各横截面，取左右叶缘稳健分位端点之间的三维距离。\n"
        "叶倾角：从叶基向叶尖沿中脉前段拟合局部方向，与水平面计算夹角。\n\n"
        "重要限制：\n"
        "1. 没有人工端点时，PCA 只能给出两个候选端点，不能识别真实叶基/叶尖。\n"
        "2. 建议在人工端点模板中填写各实例的叶基、叶尖三维坐标。\n"
        "3. 当前中心线是几何估计，不等于真实中脉语义识别。\n"
        "4. 宽度端点由点云分位数估计，点云缺边会造成低估。\n"
        "5. 叶倾角依赖向上向量，必须确认与输入PLY坐标系一致。\n"
        "6. 标定叶片的长度会按人工值缩放，不构成独立精度验证。\n"
        "所有CSV为UTF-8 BOM编码，测量数字保留四位小数。\n",
        encoding="utf-8")
    print(f"V6 完成：{len(leaf_ids)} 个叶片实例")
    print(f"尺度系数：{scale:.6f} 厘米/原始单位")
    print(f"汇总文件：{out/'番茄叶片表型汇总_V6.csv'}")

if __name__ == "__main__":
    main()
