# -*- coding: utf-8 -*-
"""
01 | 把旧 COLMAP + 黑白背景mask制作成 Nerfstudio 数据集。
运行: python nerfstudio_mask_rebuild.py
需要 pip install numpy pillow
只处理已注册的COLMAP照片。不会修改原图、旧COLMAP、已有训练结果。
"""
import argparse
import json
import math
import shutil
import struct
import subprocess
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image


MODELS = {
    0: ("SIMPLE_PINHOLE", 3),
    1: ("PINHOLE", 4),
    2: ("SIMPLE_RADIAL", 4),
    3: ("RADIAL", 5),
    4: ("OPENCV", 8),
    5: ("OPENCV_FISHEYE", 8),
    6: ("FULL_OPENCV", 12),
    7: ("FOV", 5),
    8: ("SIMPLE_RADIAL_FISHEYE", 4),
    9: ("RADIAL_FISHEYE", 5),
    10: ("THIN_PRISM_FISHEYE", 12),
}


def unpack(file, fmt):
    size = struct.calcsize("<" + fmt)
    buffer = file.read(size)
    if len(buffer) != size:
        raise EOFError("COLMAP二进制模型不完整")
    return struct.unpack("<" + fmt, buffer)


def read_cameras(folder):
    folder = Path(folder)
    output = {}
    binary = folder / "cameras.bin"
    if binary.is_file():
        with binary.open("rb") as f:
            n = unpack(f, "Q")[0]
            for _ in range(n):
                cid, mid, w, h = unpack(f, "iiQQ")
                if mid not in MODELS:
                    raise ValueError(f"未知COLMAP相机模型ID: {mid}")
                model, param_count = MODELS[mid]
                params = unpack(f, "d" * param_count)
                output[cid] = dict(model=model, w=int(w), h=int(h), params=params)
    else:
        path = folder / "cameras.txt"
        if not path.is_file():
            raise FileNotFoundError("COLMAP目录中缺少 cameras.bin 或 cameras.txt")
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            bits = line.split()
            cid, model, w, h = int(bits[0]), bits[1], int(bits[2]), int(bits[3])
            output[cid] = dict(model=model, w=w, h=h,
                               params=tuple(map(float, bits[4:])))
    return output


def read_images(folder, keep_points=False):
    folder = Path(folder)
    result = {}
    binary = folder / "images.bin"
    if binary.is_file():
        with binary.open("rb") as f:
            n = unpack(f, "Q")[0]
            for _ in range(n):
                info = unpack(f, "i4d3di")
                image_id, q, t, camera_id = (int(info[0]), info[1:5],
                                             info[5:8], int(info[8]))
                chars = []
                while True:
                    char = f.read(1)
                    if char == b"\x00":
                        break
                    if not char:
                        raise EOFError("COLMAP图像文件名损坏")
                    chars.append(char)
                name = b"".join(chars).decode("utf-8")
                count = unpack(f, "Q")[0]
                if keep_points:
                    pairs = [unpack(f, "ddq") for _ in range(count)]
                    xy = np.asarray([(a,b) for a,b,_ in pairs], dtype=np.float64).reshape(-1,2)
                    point_ids = np.asarray([v for _,_,v in pairs], dtype=np.int64)
                else:
                    f.seek(24 * count, 1)
                    xy, point_ids = None, None
                result[image_id] = dict(name=name, camera_id=camera_id,
                                        q=np.asarray(q), t=np.asarray(t),
                                        xy=xy, point_ids=point_ids)
    else:
        path = folder / "images.txt"
        if not path.is_file():
            raise FileNotFoundError("缺少 images.bin 或 images.txt")
        lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()
                 if line.strip() and not line.lstrip().startswith("#")]
        if len(lines) % 2:
            raise ValueError("COLMAP images.txt 缺少二维点行")
        for k in range(0,len(lines),2):
            a = lines[k].split()
            image_id, q, t, camera_id, name = (int(a[0]), np.array(list(map(float,a[1:5]))),
                                                np.array(list(map(float,a[5:8]))),
                                                int(a[8]), " ".join(a[9:]))
            point_tokens = lines[k+1].split()
            xy, point_ids = None,None
            if keep_points:
                v = np.array(point_tokens,dtype=object).reshape(-1,3)
                xy = v[:,:2].astype(float)
                point_ids = np.array([int(s) for s in v[:,2]],dtype=np.int64)
            result[image_id] = dict(name=name,camera_id=camera_id,q=q,t=t,
                                    xy=xy,point_ids=point_ids)
    return result


def read_points3d(folder):
    folder=Path(folder)
    output={}
    binary=folder/"points3D.bin"
    if binary.exists():
        with binary.open("rb") as f:
            n=unpack(f,"Q")[0]
            for _ in range(n):
                value=unpack(f,"Q3d3Bd")
                pid=int(value[0])
                xyz=np.asarray(value[1:4], dtype=np.float64)
                rgb=np.asarray(value[4:7],dtype=np.uint8)
                error=float(value[7])
                count=unpack(f,"Q")[0]
                track=[unpack(f,"ii") for _ in range(count)]
                output[pid]=dict(xyz=xyz,rgb=rgb,error=error,track=track)
    else:
        path=folder/"points3D.txt"
        if not path.exists():
            raise FileNotFoundError("COLMAP目录中缺少 points3D.bin 或 points3D.txt")
        for ln in path.read_text(encoding="utf-8").splitlines():
            if not ln.strip() or ln.lstrip().startswith("#"):continue
            items=ln.split()
            pid=int(items[0])
            output[pid]=dict(
                xyz=np.asarray(items[1:4],dtype=float),
                rgb=np.asarray(items[4:7],dtype=np.uint8),
                error=float(items[7]),
                track=[(int(items[i]),int(items[i+1]))
                       for i in range(8,len(items),2)])
    return output


def qvec2rot(q):
    w,x,y,z = np.asarray(q, dtype=np.float64)
    return np.array([
        [1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)],
        [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)],
        [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)]
    ],dtype=np.float64)


# Official Nerfstudio colmap_to_json convention: swap y/z world axes, negate new z.
APPLIED=np.array([[1,0,0,0],[0,0,1,0],[0,-1,0,0]],dtype=np.float64)


def pose_to_nerfstudio(image):
    w2c=np.eye(4, dtype=np.float64)
    w2c[:3,:3]=qvec2rot(image["q"])
    w2c[:3,3]=image["t"]
    c2w=np.linalg.inv(w2c)
    c2w[:3,1:3]*=-1   # COLMAP/OpenCV camera -> Nerfstudio/OpenGL
    world=np.eye(4)
    world[:3,:4]=APPLIED
    return world@c2w


def intrinsics(camera):
    m=camera["model"]
    p=list(map(float,camera["params"]))
    ans=dict(w=camera["w"],h=camera["h"],camera_model="OPENCV",
             k1=0.0,k2=0.0,k3=0.0,p1=0.0,p2=0.0)
    if m=="SIMPLE_PINHOLE":
        f,cx,cy=p;fx=fy=f
    elif m=="PINHOLE":
        fx,fy,cx,cy=p
    elif m=="SIMPLE_RADIAL":
        f,cx,cy,k1=p;fx=fy=f;ans["k1"]=k1
    elif m=="RADIAL":
        f,cx,cy,k1,k2=p;fx=fy=f;ans.update(k1=k1,k2=k2)
    elif m=="OPENCV":
        fx,fy,cx,cy,k1,k2,p1,p2=p
        ans.update(k1=k1,k2=k2,p1=p1,p2=p2)
    else:
        raise ValueError(
            f"当前简单程序不支持COLMAP的 {m} 镜头模型，请把输出信息发给我。")
    ans.update(fl_x=fx,fl_y=fy,cx=cx,cy=cy)
    return ans


def find_mask(folder, name):
    # The COLMAP image mask format is frame_001.jpg.png.
    stem=Path(name).stem
    for possibility in [name+".png",stem+".png",name]:
        f=Path(folder)/possibility
        if f.is_file():return f
    return None


def write_ply(path, xyz, rgb):
    """PLY pointcloud in Nerfstudio *saved* coordinate system (before dataparser)."""
    xyz=np.asarray(xyz,dtype=np.float32)
    rgb=np.asarray(rgb,dtype=np.uint8)
    dtype=np.dtype([("x","<f4"),("y","<f4"),("z","<f4"),
                    ("red","u1"),("green","u1"),("blue","u1")])
    data=np.empty(len(xyz),dtype=dtype)
    for j,k in enumerate(("x","y","z")):data[k]=xyz[:,j]
    for j,k in enumerate(("red","green","blue")):data[k]=rgb[:,j]
    with Path(path).open("wb") as f:
        header=("ply\nformat binary_little_endian 1.0\n"
                f"element vertex {len(data)}\n"
                "property float x\nproperty float y\nproperty float z\n"
                "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
        f.write(header.encode("ascii"))
        data.tofile(f)


def make_dataset(image_folder, mask_folder, sparse_folder, dataset, num_downscales=2):
    image_folder,mask_folder,sparse_folder,dataset=map(Path,(
        image_folder,mask_folder,sparse_folder,dataset))
    if num_downscales < 0 or num_downscales > 4:
        raise ValueError("--num-downscales 需要在 0 到 4 之间")
    cams=read_cameras(sparse_folder)
    images=read_images(sparse_folder,keep_points=False)
    if not images:raise ValueError("COLMAP没有注册任何图像")
    points=read_points3d(sparse_folder)
    if dataset.exists() and any(dataset.iterdir()):
        raise FileExistsError("输出目录非空，为避免覆盖请使用新目录："+str(dataset))
    (dataset/"images").mkdir(parents=True,exist_ok=True)
    (dataset/"masks").mkdir(exist_ok=True)
    (dataset/"colmap"/"sparse"/"0").mkdir(parents=True,exist_ok=True)
    rows=[]
    fractions=[]
    used=set()
    for image_id,im in sorted(images.items(),key=lambda kv:kv[1]["name"]):
        name=im["name"]
        if Path(name).name!=name:
            raise ValueError("本程序只支持图片文件夹中平铺的frame_xxx.jpg，不支持子文件夹："+name)
        src=image_folder/name
        mask=find_mask(mask_folder,name)
        if not src.is_file():
            raise FileNotFoundError("原图缺失："+str(src))
        if mask is None:
            raise FileNotFoundError("COLMAP掩膜缺失："+name)
        cam=cams[im["camera_id"]]
        with Image.open(src) as image:
            if image.size!=(cam["w"],cam["h"]):
                raise ValueError("COLMAP内参分辨率与原图不一致："+name)
        with Image.open(mask) as old:
            if old.size!=(cam["w"],cam["h"]):
                raise ValueError("掩膜尺寸和原图不同："+name)
            one_channel=old.convert("L")
            arr=np.asarray(one_channel,dtype=np.uint8)
        fraction=float((arr>127).mean())
        if fraction<=.001:
            raise ValueError("第"+name+"的掩膜几乎全黑，检查黑白方向")
        fractions.append(fraction)
        shutil.copy2(src,dataset/"images"/name)
        mask_image=Image.fromarray((arr>127).astype(np.uint8)*255)
        mask_name=Path(name).stem+".png"
        mask_image.save(dataset/"masks"/mask_name)
        # Images and masks must have matching downscale levels and dimensions.
        # Use LANCZOS for RGB, NEAREST for categorical binary masks.
        for level in range(1, num_downscales + 1):
            factor=2**level
            new_size=(max(1,cam["w"]//factor),
                      max(1,cam["h"]//factor))
            image_down_dir=dataset/("images_"+str(factor))
            mask_down_dir=dataset/("masks_"+str(factor))
            image_down_dir.mkdir(exist_ok=True)
            mask_down_dir.mkdir(exist_ok=True)
            with Image.open(src) as image_original:
                rgb=image_original.convert("RGB")
                rgb.resize(new_size,Image.LANCZOS).save(
                    image_down_dir/name,quality=95)
            mask_image.resize(new_size,Image.NEAREST).save(
                mask_down_dir/mask_name)
        cam_details=intrinsics(cam)
        pose=pose_to_nerfstudio(im)
        row=dict(file_path="images/"+name,
                 mask_path="masks/"+Path(name).stem+".png",
                 transform_matrix=pose.tolist(),
                 colmap_im_id=image_id)
        row.update(cam_details) # Each of your 120 frames has separate intrinsics.
        rows.append(row)
        used.add(name)
    transformed_xyz=np.array([APPLIED[:3,:3]@p["xyz"] for p in points.values()],
                             dtype=np.float32).reshape(-1,3)
    rgb=np.array([p["rgb"] for p in points.values()],
                 dtype=np.uint8).reshape(-1,3)
    write_ply(dataset/"sparse_pc.ply",transformed_xyz,rgb)
    meta={
        "camera_model":"OPENCV",
        "applied_transform":APPLIED.tolist(),
        "ply_file_path":"sparse_pc.ply",
        "frames":rows,
    }
    (dataset/"transforms.json").write_text(
        json.dumps(meta,ensure_ascii=False,indent=2),encoding="utf-8")
    for path in sparse_folder.iterdir():
        if path.is_file() and path.suffix.lower() in (".bin",".txt"):
            shutil.copy2(path,dataset/"colmap"/"sparse"/"0"/path.name)
    report={
        "registered_images":len(rows),
        "colmap_camera_records":len(cams),
        "colmap_sparse_points":len(points),
        "mean_foreground_mask_fraction":sum(fractions)/len(fractions),
        "training_mask_semantics":"white=use, black=ignore",
        "image_source":str(image_folder),
        "mask_source":str(mask_folder),
        "sparse_source":str(sparse_folder),
        "num_downscales":num_downscales
    }
    (dataset/"dataset_report.json").write_text(
        json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    return report




def find_sparse_folder(p):
    p=Path(p)
    for candidate in (p,p/"sparse"/"0",p/"sparse"):
        if ((candidate/"cameras.bin").is_file() or (candidate/"cameras.txt").is_file()) and (
            (candidate/"images.bin").is_file() or (candidate/"images.txt").is_file()):
            return candidate
    raise FileNotFoundError("请传COLMAP的 sparse/0（含cameras.bin/images.bin）")


def main():
    parser=argparse.ArgumentParser(
        description="使用已有COLMAP模型+背景掩膜，自动生成可训练的Nerfstudio数据（不弹窗）。")
    parser.add_argument("--data","--images",dest="data",type=Path,required=True,
                        help="输入图片目录，例如 /hy-tmp/plant_data/images/images")
    parser.add_argument("--mask-dir","--masks",dest="masks",type=Path,required=True,
                        help="COLMAP背景掩膜目录（不是SAM2实例掩膜）")
    parser.add_argument("--colmap-model-path",type=Path,required=True,
                        help="已有COLMAP sparse/0 目录；也可指向上级output")
    parser.add_argument("--output-dir",type=Path,required=True,
                        help="全新的结果目录（已有非空目录不会覆盖）")
    parser.add_argument("--num-downscales",type=int,default=2,
                        help="生成 images_2/masks_2 和 images_4/masks_4")
    parser.add_argument("--skip-colmap",action="store_true",
                        help="兼容ns-process-data命名；本程序本来就不运行COLMAP")
    parser.add_argument("--train",action="store_true",
                        help="完成数据准备后立即调用 ns-train")
    parser.add_argument("--method",choices=("splatfacto","nerfacto"),
                        default="splatfacto")
    args=parser.parse_args()
    try:
        for label,folder in [("图片目录",args.data),("背景掩膜目录",args.masks)]:
            if not folder.is_dir():
                raise FileNotFoundError(label+" 不存在："+str(folder))
        colmap=find_sparse_folder(args.colmap_model_path)
        if not ((colmap/"points3D.bin").is_file() or (colmap/"points3D.txt").is_file()):
            raise FileNotFoundError("COLMAP模型缺少 points3D.bin/txt")
        result=make_dataset(args.data,args.masks,colmap,args.output_dir,
                            num_downscales=args.num_downscales)
        print("\n已生成 Nerfstudio 数据集：",args.output_dir.resolve())
        print("注册图像：",result["registered_images"],
              "| 稀疏点：",result["colmap_sparse_points"])
        cmd=["ns-train",args.method,"--data",str(args.output_dir.resolve())]
        import shlex
        print("\n训练命令：\n"+shlex.join(cmd),flush=True)
        if args.train:
            if shutil.which("ns-train") is None:
                raise RuntimeError("没有找到ns-train，请先激活nerfstudio环境")
            subprocess.run(cmd,check=True)
    except Exception as e:
        parser.exit(1,"错误："+str(e)+"\n")


if __name__=="__main__":
    main()
