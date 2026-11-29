# -*- coding: utf-8 -*-
"""
阶段A：同一叶片多关键帧正负点 SAM2.1 视频追踪
只需运行：python sam2_leaf_video_track_v3.py
选择GUI v3多帧JSON；兼容v1/v2。新增纠正点后重新运行同一段。
每段都是全新的SAM2状态，仅加载当前段图像，不继承前段错误记忆。

即便茎秆也算上，后续在ID融合阶段或者计算阶段可以通过全局去茎秆来忽略。或者增加提示框，限制范围。

"""
import argparse
import contextlib
import json
import os
import re
import shutil
import sys
import traceback
import uuid
from pathlib import Path
from tkinter import Tk, filedialog, messagebox, simpledialog

import numpy as np
from PIL import Image, ImageDraw


def list_frames(folder):
    files = [p for p in Path(folder).iterdir()
             if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    files.sort(key=lambda p: [int(v) if v.isdigit() else v.lower()
                              for v in re.split(r"(\d+)", p.name)])
    if len({p.stem.lower() for p in files}) != len(files):
        raise ValueError("存在同名图像（如 frame_001.png 和 frame_001.jpg）")
    return files


def read_json(file):
    return json.loads(Path(file).read_text(encoding="utf-8"))


def save_json(file, data):
    file = Path(file)
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def parse_prompt(prompt_path):
    data = read_json(prompt_path)
    if data.get("schema") not in ("single_leaf_sam2_v1", "single_leaf_sam2_v2", "single_leaf_sam2_v3"):
        raise ValueError("请选择v1/v2/v3叶片提示JSON")
    folder = Path(data["images_dir"])
    if not folder.is_dir():
        chosen = filedialog.askdirectory(title="找不到原图，请重新选择图片文件夹")
        if not chosen:
            raise RuntimeError("未选择原图文件夹")
        folder = Path(chosen)
    images = list_frames(folder)
    if not images or [p.name for p in images] != data["image_names"]:
        raise ValueError("图片名称及顺序与JSON不符，请使用同一组原图")
    leaf = data["leaf_id"]
    if isinstance(leaf, bool) or not isinstance(leaf, int) or not 1 <= leaf <= 65534:
        raise ValueError("叶片ID必须是1～65534整数")
    specs = data.get("prompts") if data["schema"] == "single_leaf_sam2_v3" else [data]
    if not isinstance(specs, list) or not specs:
        raise ValueError("prompts不能为空")
    checked = []; seen = set(); image_size = None
    for spec in specs:
        index = spec["frame_index"]
        if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < len(images):
            raise ValueError("提示帧索引不合法（frame_index从0开始）")
        if index in seen or images[index].name != spec["anchor_image"]:
            raise ValueError("提示帧重复，或anchor_image与索引不符")
        seen.add(index)
        coords = np.asarray(spec["point_coords"], np.float32)
        raw_labels = np.asarray(spec["point_labels"])
        with Image.open(images[index]) as im:
            w,h = im.size
        if image_size is None:
            image_size = (w,h)
        if image_size != (w,h):
            raise ValueError("关键帧图像尺寸必须相同")
        if (coords.ndim != 2 or coords.shape[1] != 2 or not len(coords)
            or raw_labels.ndim != 1 or len(coords) != len(raw_labels)
            or not np.isfinite(coords).all() or not np.all(np.isin(raw_labels,(0,1)))
            or np.any(coords[:,0] < 0) or np.any(coords[:,0] >= w)
            or np.any(coords[:,1] < 0) or np.any(coords[:,1] >= h)):
            raise ValueError(f"第{index+1}帧提示点不合法")
        checked.append({"frame_index":index,"coords":coords,"labels":raw_labels.astype(np.int32)})
    checked.sort(key=lambda q:q["frame_index"])
    if not np.any(checked[0]["labels"] == 1):
        raise ValueError("时间最早的提示帧至少需要一个正点；后续纠正帧可只加负点")
    data["_validated_prompts"] = checked
    first = checked[0]
    return data, folder, images, first["frame_index"], leaf, first["coords"], first["labels"]


def validate_range(prompts, start, end, frames):
    if not 1 <= start <= end <= len(frames):
        raise ValueError("追踪范围不合法")
    if any(not start <= q["frame_index"]+1 <= end for q in prompts):
        raise ValueError("所有提示帧都必须落在本段追踪范围内")
    expected = None
    for path in frames[start-1:end]:
        with Image.open(path) as im:
            if expected is None:
                expected = im.size
            if im.size != expected:
                raise ValueError(f"视频帧尺寸不一致：{path.name}")


def anchor_intervals(prompts, start, end):
    positions = [q["frame_index"] for q in prompts]
    return [(start-1 if i==0 else (positions[i-1]+v)//2+1,
             end-1 if i==len(positions)-1 else (v+positions[i+1])//2)
            for i,v in enumerate(positions)]


def select_range(prompt, anchor, total):
    """v2 GUI JSON stores range. Previous v1 JSON asks beginner via two popups."""
    if "segment_start" in prompt and "segment_end" in prompt:
        start, end = int(prompt["segment_start"]), int(prompt["segment_end"])
    else:
        messagebox.showinfo("旧版种子点JSON",
                            "检测到之前保存的JSON。\n"
                            "现在请选择本段追踪的开始和结束帧。\n"
                            "例如L1从第18帧出错，第一段就填写 1 和 17。")
        start = simpledialog.askinteger("第一步：开始帧", "本段从第几张图片开始？",
                                        initialvalue=1, minvalue=1, maxvalue=total)
        if start is None:
            return None
        end = simpledialog.askinteger("第二步：结束帧", "本段追踪到第几张图片？",
                                      initialvalue=total, minvalue=1, maxvalue=total)
        if end is None:
            return None
    if not (1 <= start <= anchor + 1 <= end <= total):
        raise ValueError(f"范围不正确！应满足 开始帧 ≤ 关键帧{anchor+1} ≤ 结束帧，且在1~{total}之间。")
    return start, end


def sam2_root():
    for p in Path(__file__).resolve().parents:
        if (p/"sam2"/"build_sam.py").is_file():
            return p
    return None


def find_checkpoint(root):
    if root:
        for name in (
            "sam2.1_hiera_base_plus.pt", "sam2.1_hiera_large.pt",
            "sam2.1_hiera_small.pt", "sam2.1_hiera_tiny.pt"
        ):
            file = root/"checkpoints"/name
            if file.is_file():
                return file
    file = filedialog.askopenfilename(
        title="请选择SAM2.1权重文件（.pt）",
        filetypes=[("模型权重","*.pt"),("所有文件","*.*")])
    if not file:
        raise RuntimeError("没有选择SAM2模型权重")
    return Path(file)


def checkpoint_cfg(path):
    names = {
        "sam2.1_hiera_base_plus": "sam2.1_hiera_b+.yaml",
        "sam2.1_hiera_large": "sam2.1_hiera_l.yaml",
        "sam2.1_hiera_small": "sam2.1_hiera_s.yaml",
        "sam2.1_hiera_tiny": "sam2.1_hiera_t.yaml",
    }
    key = Path(path).stem.lower()
    if key not in names:
        raise ValueError("请选择官方 SAM2.1 的base_plus/large/small/tiny权重。")
    return "configs/sam2.1/" + names[key]


def make_numbered_jpegs(frames, staging_root, start, end):
    """Only convert segment [start,end] (1-based inclusive); no other frames enter SAM2 state."""
    directory = staging_root/f"segment_{start:03d}_{end:03d}"
    signatures = [
        [str(p.resolve()), p.stat().st_size, p.stat().st_mtime_ns]
        for p in frames[start-1:end]
    ]
    index_file = directory/"index.json"
    if index_file.exists():
        try:
            if (read_json(index_file) == signatures and
                all((directory/f"{i:05d}.jpg").is_file()
                    for i in range(len(signatures)))):
                return directory
        except (ValueError, OSError):
            pass
    if directory.exists():
        shutil.rmtree(directory)
    directory.mkdir(parents=True)
    for i, original in enumerate(frames[start-1:end]):
        dest = directory/f"{i:05d}.jpg"
        if original.suffix.lower() in (".jpg", ".jpeg"):
            try:
                os.link(original, dest)
            except OSError:
                shutil.copy2(original, dest)
        else:
            with Image.open(original) as im:
                im.convert("RGB").save(dest, quality=97)
    save_json(index_file, signatures)
    return directory


def save_mask_and_preview(image_file, raw_mask, leaf, masks, previews):
    with Image.open(image_file) as im:
        image = im.convert("RGB")
    width, height = image.size
    if raw_mask.shape != (height, width):
        raise ValueError(f"mask尺寸不一致：{image_file.name}")
    mask = np.asarray(raw_mask > 0, np.uint8) * 255
    Image.fromarray(mask).save(masks/(image_file.stem + ".png"))
    array = np.asarray(image).copy()
    covered = mask > 0
    array[covered] = np.clip(
        array[covered].astype(np.float32)*.53 + np.array([245,90,60])*.47,
        0, 255).astype(np.uint8)
    preview = Image.fromarray(array)
    draw = ImageDraw.Draw(preview)
    draw.rectangle((4,4,180,29), fill=(21,35,43))
    draw.text((9,10), f"L{leaf}  {image_file.stem}", fill="white")
    preview.save(previews/(image_file.stem+".jpg"), quality=90)
    return int(np.count_nonzero(covered))


def get_segments(leaf_folder, skip_name=None):
    result = []
    if not leaf_folder.exists():
        return result
    for folder in sorted(leaf_folder.iterdir()):
        if not folder.is_dir() or folder.name == skip_name or folder.name.endswith((".partial", ".previous")):
            continue
        info_file = folder/"segment_info.json"
        if info_file.is_file():
            info = read_json(info_file)
            result.append((int(info["segment_start"]), int(info["segment_end"]),folder))
    return result


def check_overlap(segments_folder, start, end, segment_name):
    for other_start, other_end, other in get_segments(segments_folder, segment_name):
        if start <= other_end and other_start <= end:
            raise ValueError(
                f"本段 {start}~{end} 与已保存的 {other_start}~{other_end} 重叠。\n"
                f"为避免同一帧两次结果互相覆盖，请调整范围。已有段：{other.name}"
            )


def rebuild_combined(leaf_folder, image_files):
    """Collect all non-overlapping segment masks, leave gaps missing (not fake masks)."""
    segments = get_segments(leaf_folder/"segments")
    indexes = set()
    combined_masks = leaf_folder/"combined_masks"
    combined_previews = leaf_folder/"combined_previews"
    for d in (combined_masks, combined_previews):
        d.mkdir(parents=True, exist_ok=True)
        for file in d.glob("*"):
            if file.is_file():
                file.unlink()
    for start, end, segment_folder in segments:
        for j in range(start - 1, end):
            if j in indexes:
                raise ValueError("存在段间重叠，无法合并")
            indexes.add(j)
            stem = image_files[j].stem
            src_mask = segment_folder/"masks"/(stem+".png")
            src_preview = segment_folder/"previews"/(stem+".jpg")
            if not (src_mask.is_file() and src_preview.is_file()):
                raise ValueError(f"{segment_folder.name}缺少帧 {image_files[j].name} 的结果")
            shutil.copy2(src_mask, combined_masks/src_mask.name)
            shutil.copy2(src_preview, combined_previews/src_preview.name)
    save_json(leaf_folder/"coverage.json",{
        "status":"自动拼接的候选mask，尚需人工检查！",
        "covered_frames":[i+1 for i in sorted(indexes)],
        "missing_frames":[i+1 for i in range(len(image_files)) if i not in indexes],
        "segments":[{"start":a,"end":b,"folder":f.name} for a,b,f in segments],
    })


def legacy_folder(frames_dir, leaf, anchor_file):
    # Existing 2026 v1 script stored tracks/L01_from_frame_001/.
    old_name = f"L{leaf:02d}_from_{anchor_file.stem}"
    return frames_dir.parent/"sam2_leaf_groups"/"tracks"/old_name


def copy_legacy_if_requested(old_dir, frames, start, end, leaf, masks, previews):
    old_masks, old_previews = old_dir/"masks", old_dir/"previews"
    if not all((old_masks/(frames[j].stem+".png")).is_file() for j in range(start-1,end)):
        return None
    answer = messagebox.askyesno(
        "可以直接复用旧结果",
        f"找到了你之前跟踪 L{leaf} 的旧结果：\n{old_dir}\n\n"
        f"是否直接复制其中第{start}～{end}帧？\n"
        "这样无需重新运行SAM2，也不会复制错误帧。\n"
        "【仅在你已逐帧确认这一段正确时点“是”】\n"
        "点“否”将重新计算这段。")
    if not answer:
        return None
    sizes = {}
    for j in range(start-1,end):
        fname = frames[j]
        with Image.open(old_masks/(fname.stem+".png")) as im:
            mask = np.asarray(im.convert("L")) > 0
        sizes[j] = save_mask_and_preview(fname, mask, leaf, masks, previews)
    return sizes


def run_prompted_video(model, state, frames, prompts, leaf, start, end, emit):
    """Resolve corrections chronologically, then propagate clean per-anchor states.

    A negative-only correction uses the preceding tracked mask as its prior.
    All correction frames are conditioning frames (predictor option required).
    emit(global_index, boolean_mask) is called exactly once per output frame.
    """
    offset = start-1
    def unpack(ids, scores):
        objects = [int(x) for x in ids]
        if leaf not in objects:
            raise RuntimeError(f"SAM2没有返回叶片L{leaf}")
        score = scores[objects.index(leaf),0]
        if hasattr(score,"detach"):
            score = score.detach().cpu().numpy()
        return np.asarray(score) > 0
    resolved = []
    previous = None
    for prompt in prompts:
        current = prompt["frame_index"] - offset
        if previous is not None:
            # Populate target-frame output logits, so negative-only corrections
            # refine a real previous prediction rather than starting from nothing.
            reached = False
            for idx, ids, scores in model.propagate_in_video(
                    state, start_frame_idx=previous,
                    max_frame_num_to_track=current-previous, reverse=False):
                if int(idx) == current:
                    reached = True
            if not reached:
                raise RuntimeError("无法传播到纠正帧")
        print(f"应用提示：第{prompt['frame_index']+1}帧，"
              f"正点{int((prompt['labels']==1).sum())}，负点{int((prompt['labels']==0).sum())}",flush=True)
        _, ids, scores = model.add_new_points_or_box(
            state, frame_idx=current, obj_id=leaf,
            points=prompt["coords"], labels=prompt["labels"], clear_old_points=True)
        resolved.append({"frame_index":prompt["frame_index"], "mask":unpack(ids,scores)})
        previous = current
    written = set(); provenance = []
    for anchor,(lo,hi) in zip(resolved,anchor_intervals(prompts,start,end)):
        idx = anchor["frame_index"]
        # Save the prompt result directly, including negative-only refinements.
        emit(idx,anchor["mask"]); written.add(idx)
        provenance.append({"frame_index":idx,"anchor_frame_index":idx,"direction":"prompt"})
        for reverse,target in ((False,hi),(True,lo)):
            if idx == target:
                continue
            # Clean independent pass, all resolved correction masks are anchors.
            model.reset_state(state)
            for q in resolved:
                model.add_new_mask(state, frame_idx=q["frame_index"]-offset,
                                   obj_id=leaf, mask=q["mask"])
            for local,ids,scores in model.propagate_in_video(
                    state,start_frame_idx=idx-offset,
                    max_frame_num_to_track=abs(target-idx),reverse=reverse):
                j = int(local)+offset
                if j == idx:
                    continue
                if not lo <= j <= hi or j in written:
                    raise RuntimeError(f"传播帧越界或重复：{j+1}")
                emit(j,unpack(ids,scores)); written.add(j)
                provenance.append({"frame_index":j,"anchor_frame_index":idx,
                                   "direction":"reverse" if reverse else "forward"})
    if written != set(range(start-1,end)):
        raise RuntimeError("传播结果有缺失帧")
    return sorted(provenance,key=lambda r:r["frame_index"])


def sam2_segment(frames, prompts, leaf, start, end, masks, previews, stages):
    checkpoint = find_checkpoint(sam2_root())
    root = sam2_root()
    if root and str(root) not in sys.path:
        sys.path.insert(0,str(root))
    try:
        import torch
        from sam2.build_sam import build_sam2_video_predictor
    except ImportError as ex:
        raise RuntimeError("请在已经安装SAM2的环境中运行") from ex
    using_gpu = bool(torch.cuda.is_available())
    if not using_gpu and not messagebox.askyesno("没有CUDA显卡","CPU会很慢，继续吗？"):
        raise RuntimeError("用户取消CPU运行")
    stages.mkdir(parents=True,exist_ok=True)
    numbered = make_numbered_jpegs(frames, stages, start, end)
    model = build_sam2_video_predictor(
        checkpoint_cfg(checkpoint), str(checkpoint), device="cuda" if using_gpu else "cpu",
        hydra_overrides_extra=["++model.add_all_frames_to_correct_as_cond=true"])
    if not getattr(model,"add_all_frames_to_correct_as_cond",False):
        raise RuntimeError("SAM2代码缺少多纠正帧支持，请更新SAM2代码")
    area = {}
    cast = (torch.autocast("cuda",dtype=torch.bfloat16 if torch.cuda.is_bf16_supported()
                            else torch.float16) if using_gpu else contextlib.nullcontext())
    try:
        with torch.inference_mode(),cast:
            state = model.init_state(video_path=str(numbered),offload_video_to_cpu=True,
                                     offload_state_to_cpu=True)
            def emit(idx, mask):
                area[idx] = save_mask_and_preview(frames[idx],mask,leaf,masks,previews)
                if len(area)%5 == 0:
                    print(f"已保存{len(area)}/{end-start+1}帧",flush=True)
            sources = run_prompted_video(model,state,frames,prompts,leaf,start,end,emit)
            save_json(masks.parent/"frame_sources.json",sources)
        return area
    finally:
        del model
        if using_gpu:
            torch.cuda.empty_cache()


def track_one(json_file, start=None, end=None):
    prompt, folder, frames, anchor, leaf, coords, labels = parse_prompt(json_file)
    bounds = (start,end) if start is not None and end is not None \
             else select_range(prompt,anchor,len(frames))
    if bounds is None:
        return None
    start,end = bounds
    prompts = prompt["_validated_prompts"]
    validate_range(prompts,start,end,frames)
    leaf_folder = folder.parent/"sam2_leaf_groups"/"tracks"/f"L{leaf:02d}"
    segments = leaf_folder/"segments"
    name = f"from_{frames[anchor].stem}__{start:03d}_{end:03d}"  # same segment identity permits correction replacement
    finished = segments/name
    check_overlap(segments,start,end,name)
    if finished.exists() and not messagebox.askyesno(
        "同一段已经追过",
        f"第{start}～{end}帧的结果已经存在，重新运行并替换这段吗？"):
        return None
    if not messagebox.askyesno(
        "确认分段追踪",
        f"叶片：L{leaf}\n提示帧：{[q['frame_index']+1 for q in prompts]}\n"
        f"仅追踪第{start}～{end}帧，共{end-start+1}张。\n\n"
        "本段会创建全新的SAM2记忆，不继承其他段。\n现在开始吗？"):
        return None
    segments.mkdir(parents=True,exist_ok=True)
    staging = segments/(name+".partial")
    if staging.exists():
        shutil.rmtree(staging)
    mask_dir,preview_dir=staging/"masks",staging/"previews"
    mask_dir.mkdir(parents=True)
    preview_dir.mkdir(parents=True)
    try:
        # Always recompute corrected prompts; never substitute stale legacy masks.
        area = sam2_segment(frames,prompts,leaf,start,end,mask_dir,preview_dir,
                            folder.parent/"sam2_leaf_groups"/"_staging_frames")
        source = "sam2_multi_prompt"
        info={
            "leaf_id":leaf,
            "anchor_image":frames[anchor].name,
            "prompt_frames":[q["frame_index"]+1 for q in prompts],
            "propagation":"nearest_anchor_bidirectional_offline",
            "segment_start":start,
            "segment_end":end,
            "source":source,
            "review_note":"人工选定的分段不等于已逐帧审核；请检查previews里的所有图片。",
            "frame_areas":[
                {"image":frames[j].name,"mask_pixels":area[j]}
                for j in range(start-1,end)]
        }
        save_json(staging/"segment_info.json",info)
        shutil.copy2(json_file,staging/"used_prompt.json")
        if finished.exists():
            backup = segments/(name+".previous")
            if backup.exists():
                shutil.rmtree(backup)
            finished.rename(backup)
            try:
                staging.rename(finished)
                shutil.rmtree(backup)
            except Exception:
                if finished.exists():
                    shutil.rmtree(finished)
                backup.rename(finished)
                raise
        else:
            staging.rename(finished)
    except Exception:
        if staging.exists():
            shutil.rmtree(staging)
        raise
    rebuild_combined(leaf_folder,frames)
    return leaf_folder,finished


def main():
    parser=argparse.ArgumentParser(description="SAM2同一叶片多帧正负点跟踪")
    parser.add_argument("--validate",type=Path,help="只检查提示JSON和帧尺寸，不运行GPU")
    args=parser.parse_args()
    if args.validate:
        data,folder,frames,anchor,leaf,coords,labels=parse_prompt(args.validate)
        prompts=data["_validated_prompts"]
        validate_range(prompts,int(data["segment_start"]),int(data["segment_end"]),frames)
        print(f"验证通过：L{leaf}，提示帧={[q['frame_index']+1 for q in prompts]}")
        return
    root=Tk()
    root.withdraw()
    try:
        prompt_file=filedialog.askopenfilename(
            title="选择v3多帧提示JSON（兼容v1/v2）",
            filetypes=[("JSON文件","*.json")])
        if not prompt_file:
            return
        answer=track_one(prompt_file)
        if answer:
            leaf_folder,segment_folder=answer
            print(f"完成：{segment_folder}",flush=True)
            print(f"拼接候选：{leaf_folder/'combined_previews'}",flush=True)
            messagebox.showinfo(
                "分段跟踪完成",
                f"本段已保存：\n{segment_folder}\n\n"
                f"查看每帧预览：\n{segment_folder/'previews'}\n\n"
                f"同一叶片多段候选拼接：\n{leaf_folder/'combined_previews'}\n\n"
                "注意：请逐帧检查！怀疑错误的帧不能用于后续3D融合。")
    except Exception as err:
        traceback.print_exc()
        messagebox.showerror("运行出错",f"{err}\n\n详细信息见终端。")
    finally:
        root.destroy()


if __name__=="__main__":
    main()
