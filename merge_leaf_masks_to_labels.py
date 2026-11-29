# -*- coding: utf-8 -*-
"""
merge_leaf_masks_to_labels.py
合并 SAM2 单叶分段掩膜为 2D 多ID label PNG，用于 lift_instances_to_3d_v10.py。

Linux GPU服务器：无图形界面，仅CLI参数。
pip install numpy pillow

example:
 python merge_leaf_masks_to_labels.py \
   --tracks /hy-tmp/sam2_leaf_groups/tracks \
   --output-dir /hy-tmp/instance_labels \
   --transforms /hy-tmp/nerfstudio_data/transforms.json

输出示例：frame_051.png，像素值 0=未知、1=L1、2=L2；
对有重叠的不同单叶掩膜区域直接置0（不擅自选择ID）。
没有任何可信单叶掩膜的帧不生成PNG，避免把缺失追踪伪装成背景真值。
"""
import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image


def normalize_stem(path):
    name = Path(path).name
    if name.lower().endswith(".png"):
        name = name[:-4]
    if name.lower().endswith((".jpg", ".jpeg")):
        name = name.rsplit(".", 1)[0]
    return name.lower()


def discover_masks(tracks):
    tracks=Path(tracks)
    if (tracks/"tracks").is_dir():
        tracks=tracks/"tracks"
    if not tracks.is_dir():
        raise FileNotFoundError("SAM2 tracks目录不存在："+str(tracks))
    found={}
    for d in sorted(tracks.iterdir()):
        if not d.is_dir():
            continue
        m=re.fullmatch(r"L0*([1-9]\d*)",d.name,re.I)
        if m is None:
            continue
        leaf_id=int(m.group(1))
        if leaf_id>65534:
            raise ValueError("实例ID不能超过65534")
        mask_dir=d/"combined_masks"
        if not mask_dir.is_dir():
            continue
        files={}
        for path in sorted(mask_dir.glob("*.png")):
            stem=normalize_stem(path)
            if stem in files:
                raise ValueError(f"同一叶片有重复帧名: {stem}")
            files[stem]=path
        if files:
            found[leaf_id]=files
    if not found:
        raise ValueError(
            "没有发现 L01/combined_masks/*.png。\n"
            "请把SAM2分段结果的tracks目录传给--tracks。"
            "不能使用combined_previews彩色预览图。")
    return dict(sorted(found.items()))


def select_frames(mask_folders, transforms_file=None):
    frames=defaultdict(dict)
    for leaf_id, files in mask_folders.items():
        for stem, path in files.items():
            frames[stem][leaf_id]=path
    if transforms_file is None:
        return dict(frames), None, []
    meta=json.loads(Path(transforms_file).read_text(encoding="utf-8"))
    pairs={}
    for item in meta["frames"]:
        full_name=Path(item["file_path"]).name
        stem=Path(full_name).stem.lower()
        if stem in pairs:
            raise ValueError(f"transforms.json有重复帧: {stem}")
        pairs[stem]=item
    selected={stem:leaf_masks for stem,leaf_masks in frames.items() if stem in pairs}
    unmatched=sorted(set(frames)-set(pairs))
    if not selected:
        raise ValueError(
            "SAM2掩膜的frame_xxx与transforms.json里的图片完全无法对应。\n"
            "检查是否同一批120张照片。")
    return selected, pairs, unmatched


def merge_one_frame(leaf_files, frame_name):
    canvas=None
    conflicts=None
    source_pixels={}
    for lid, path in sorted(leaf_files.items()):
        with Image.open(path) as source:
            if source.mode not in ("L", "1", "P", "I;16", "I", "RGB", "RGBA"):
                raise ValueError(f"未知掩膜图像格式: {path}: {source.mode}")
            ar=np.asarray(source)
            if ar.ndim==3:
                raise ValueError(
                    f"不能使用RGB彩色预览图作mask：{path}。\n"
                    "请使用L01/combined_masks里的黑白PNG。")
            mask=ar>127 if ar.dtype.kind in "ui" and ar.max() > 1 else ar>0
        if canvas is None:
            dtype=np.uint16 if max(leaf_files)>255 else np.uint8
            canvas=np.zeros(mask.shape,dtype=dtype)
            conflicts=np.zeros(mask.shape,dtype=bool)
        elif mask.shape!=canvas.shape:
            raise ValueError(f"{frame_name} 中L{lid}图像尺寸不同，不能直接合并: {path}")
        source_pixels[str(lid)]=int(np.count_nonzero(mask))
        overlap=mask&(canvas!=0)&(canvas!=lid)
        conflicts|=overlap
        canvas[mask&(canvas==0)]=lid
    canvas[conflicts]=0
    return canvas,source_pixels,int(np.count_nonzero(conflicts))


def merge_masks(tracks, output_dir, transforms=None):
    leaves=discover_masks(tracks)
    frames, transform_frames, unmatched=select_frames(leaves,transforms)
    output=Path(output_dir)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(
            "输出文件夹已经有文件，为避免覆盖请换新文件夹："+str(output))
    output.mkdir(parents=True,exist_ok=True)
    report=dict(
        id_semantics="0=unknown/unassigned, 1=L1, 2=L2, ...",
        no_mask_means="not annotated; no label PNG is written",
        overlap_rule="overlapping nonzero IDs are set to 0",
        leaf_source_counts={str(lid):len(files) for lid,files in leaves.items()},
        frames=[],
        unmatched_masks_not_in_transforms=unmatched,
        source_tracks=str(Path(tracks).resolve()),
        source_transforms=str(Path(transforms).resolve()) if transforms else None,
        warning="候选标签未自动审核；只有二维掩膜质量和相机图像空间对齐后才能进行3D匹配"
    )
    conflict_frames=0
    sizes=set()
    for stem,leaf_files in sorted(frames.items()):
        label,counts,conflict_pixels=merge_one_frame(leaf_files,stem)
        h,w=label.shape
        sizes.add((w,h))
        if conflict_pixels>0:
            conflict_frames+=1
        if transform_frames:
            frame=transform_frames[stem]
            iw=frame.get("w") or json.loads(Path(transforms).read_text(encoding="utf-8")).get("w")
            ih=frame.get("h") or json.loads(Path(transforms).read_text(encoding="utf-8")).get("h")
            if iw and ih and abs(w/h - float(iw)/float(ih))>0.005:
                raise ValueError(
                    f"{stem}: 掩膜宽高比 {w}/{h} 与Nerfstudio相机 {iw}/{ih} 不一致。\n"
                    "不允许自动拉伸标签。需先保证原图和Nerfstudio图像同一几何空间。")
        if label.dtype==np.uint16:
            Image.fromarray(label,mode="I;16").save(output/(stem+".png"))
        else:
            Image.fromarray(label).save(output/(stem+".png"))
        report["frames"].append(dict(
            frame=stem,available_leaf_ids=sorted(leaf_files),
            mask_foreground_pixels=counts,
            conflict_pixels=conflict_pixels,
            output_label_counts={str(k):int(c)
                  for k,c in zip(*np.unique(label[label>0],return_counts=True))}
        ))
    if len(sizes)!=1:
        raise ValueError(
            "不同帧的SAM2掩膜分辨率不一致。\n"
            "lift_instances_to_3d_v10.py期望所有label具有统一分辨率。")
    report["number_of_label_frames"]=len(report["frames"])
    report["number_of_conflict_frames"]=conflict_frames
    report["label_size"]=list(next(iter(sizes)))
    report["ids"]=sorted(leaves)
    # keep report outside of the labels folder? v10 only glob PNG, JSON fine.
    (output/"merge_report.json").write_text(
        json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    return report


def main():
    parser=argparse.ArgumentParser(
        description="SAM2 L01/L02 combined_masks合并为单通道多ID label图片")
    parser.add_argument("--tracks",type=Path,required=True,
        help="sam2_leaf_groups/tracks目录，包含L01/combined_masks、L02/combined_masks")
    parser.add_argument("--output-dir",type=Path,required=True,
        help="新建输出目录，将生成frame_001.png等多ID标签图")
    parser.add_argument("--transforms",type=Path,
        help="可选：Nerfstudio transforms.json；限制输出帧并检查宽高比")
    a=parser.parse_args()
    try:
        report=merge_masks(a.tracks,a.output_dir,a.transforms)
        print("合并完成！")
        print("已合并叶片：",report["ids"])
        print("生成多ID label:",report["number_of_label_frames"],"张")
        print("含掩膜重叠的帧：",report["number_of_conflict_frames"])
        print("分辨率：",report["label_size"])
        print("输出目录：",a.output_dir.resolve())
        print("未追踪的帧不会生成label；0代表未赋值，也可能是未标注的叶片。")
        print("下一步可以把本目录作为v10的 --labels 参数。")
    except Exception as ex:
        parser.exit(1,"错误："+str(ex)+"\n")


if __name__=="__main__":
    main()
