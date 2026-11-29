# -*- coding: utf-8 -*-
"""
阶段A · 第一步：单叶跨帧正负点标注。
运行：python sam2_leaf_seed_gui_v3.py
无需命令行参数。需要：pip install pillow
"""
import json
import re
import tkinter as tk
from pathlib import Path
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk


def image_list(folder):
    files = [p for p in Path(folder).iterdir()
             if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    files.sort(key=lambda p: [int(x) if x.isdigit() else x.lower()
                              for x in re.split(r"(\d+)", p.name)])
    if len({p.stem.lower() for p in files}) != len(files):
        raise ValueError("有重名图片（例如 frame_001.jpg 和 frame_001.png），请先整理。")
    return files


class LeafGUI:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("阶段A - 同一叶片多帧提示（切帧自动暂存）")
        self.root.geometry("1200x800")
        self.root.minsize(850, 550)
        self.images = []
        self.folder = None
        self.idx = 0
        self.points = []
        self.frame_points = {}
        self.dirty = False
        self.photo = None
        self.source_image = None
        self.view = (0, 0, 1.0)
        
        # 缩放和平移控制
        self.zoom_factor = 1.0
        self.pan_offset = [0, 0]
        self.drag_start = None
        
        self.leaf_id = tk.StringVar(value="1")
        self.segment_start = tk.StringVar(value="1")
        self.segment_end = tk.StringVar(value="120")
        self.mode = tk.StringVar(value="1")
        self.status = tk.StringVar(value="请先点击【选择图片文件夹】")
        self.make_ui()
        for variable in (self.segment_start, self.segment_end):
            variable.trace_add("write", lambda *_: self.mark_metadata_dirty())
        self.root.after(100, self.select_folder)

    def mark_metadata_dirty(self):
        if self.frame_points or self.points:
            self.dirty = True

    def make_ui(self):
        self.root.columnconfigure(1, weight=1)
        self.root.rowconfigure(0, weight=1)
        
        # 创建带滚动条的左侧面板容器
        left_container = ttk.Frame(self.root, width=315)
        left_container.grid(row=0, column=0, sticky="ns")
        left_container.grid_propagate(False)
        left_container.columnconfigure(0, weight=1)
        left_container.rowconfigure(0, weight=1)
        
        # 创建 Canvas 和 Scrollbar
        left_canvas = tk.Canvas(left_container, highlightthickness=0)
        scrollbar = ttk.Scrollbar(left_container, orient="vertical", command=left_canvas.yview)
        
        # 创建内容 Frame
        left = ttk.Frame(left_canvas, padding=10)
        
        # 配置滚动
        left_canvas.configure(yscrollcommand=scrollbar.set)
        scrollbar.grid(row=0, column=1, sticky="ns")
        left_canvas.grid(row=0, column=0, sticky="nsew")
        
        # 将内容 Frame 放入 Canvas
        canvas_frame = left_canvas.create_window((0, 0), window=left, anchor="nw")
        
        # 绑定配置事件以更新滚动区域
        def configure_scroll(event=None):
            left_canvas.configure(scrollregion=left_canvas.bbox("all"))
            # 确保 Frame 宽度与 Canvas 一致
            canvas_width = left_canvas.winfo_width()
            if canvas_width > 1:
                left_canvas.itemconfig(canvas_frame, width=canvas_width)
        
        left.bind("<Configure>", configure_scroll)
        left_canvas.bind("<Configure>", configure_scroll)
        
        # 绑定鼠标滚轮到左侧面板
        def on_mousewheel(event):
            left_canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")
        
        def bind_mousewheel(event):
            left_canvas.bind_all("<MouseWheel>", on_mousewheel)
        
        def unbind_mousewheel(event):
            left_canvas.unbind_all("<MouseWheel>")
        
        left_container.bind("<Enter>", bind_mousewheel)
        left_container.bind("<Leave>", unbind_mousewheel)
        
        # 左侧面板内容
        ttk.Button(left, text="① 选择图片文件夹", command=self.select_folder).pack(fill="x", pady=4)
        ttk.Label(left, text="② 选择清晰的关键帧", font=("Microsoft YaHei", 10, "bold")).pack(anchor="w", pady=(14, 4))
        list_frame = ttk.Frame(left)
        list_frame.pack(fill="both", expand=True)
        self.listbox = tk.Listbox(list_frame, exportselection=False, height=8)
        list_scrollbar = ttk.Scrollbar(list_frame, command=self.listbox.yview)
        self.listbox.configure(yscrollcommand=list_scrollbar.set)
        self.listbox.pack(side="left", fill="both", expand=True)
        list_scrollbar.pack(side="right", fill="y")
        self.listbox.bind("<<ListboxSelect>>", self.on_select)
        nav = ttk.Frame(left)
        nav.pack(fill="x", pady=5)
        ttk.Button(nav, text="上一帧", command=lambda: self.go(self.idx-1)).pack(side="left", expand=True, fill="x")
        ttk.Button(nav, text="下一帧", command=lambda: self.go(self.idx+1)).pack(side="left", expand=True, fill="x")

        ttk.Separator(left).pack(fill="x", pady=10)
        ttk.Label(left, text="③ 输入这片叶子的全局ID（例如3）").pack(anchor="w")
        self.leaf_entry = ttk.Entry(left, textvariable=self.leaf_id)
        self.leaf_entry.pack(fill="x", pady=5)
        ttk.Button(left, text="开始标注另一片叶子", command=self.new_leaf).pack(fill="x")
        ttk.Button(left, text="载入已有提示JSON继续修正", command=self.load_project).pack(fill="x", pady=4)
        ttk.Label(left, text="④ 本段要追踪的帧范围（包含两端）").pack(anchor="w", pady=(8, 2))
        limits = ttk.Frame(left)
        limits.pack(fill="x")
        ttk.Label(limits, text="从第").pack(side="left")
        ttk.Entry(limits, textvariable=self.segment_start, width=7).pack(side="left", padx=3)
        ttk.Label(limits, text="帧 到第").pack(side="left")
        ttk.Entry(limits, textvariable=self.segment_end, width=7).pack(side="left", padx=3)
        ttk.Label(limits, text="帧").pack(side="left")
        ttk.Label(left, text="例如追踪1～30帧，可在第1、20帧分别打点。切帧保留提示。",
                  foreground="#9b5b1f", wraplength=280).pack(anchor="w", pady=4)
        ttk.Label(left, text="⑤ 选择种子点类型").pack(anchor="w", pady=(8, 2))
        ttk.Radiobutton(left, text="绿色正点：这是我的叶子", variable=self.mode, value="1").pack(anchor="w")
        ttk.Radiobutton(left, text="红色负点：这不是我的叶子", variable=self.mode, value="0").pack(anchor="w")
        ttk.Label(left, text="• 左键加点\n• Shift+左键删除附近点\n• 绿色/红色由上方选项决定",
                  foreground="#555").pack(anchor="w", pady=6)
        ttk.Button(left, text="撤销上一个点", command=self.undo).pack(fill="x", pady=3)
        ttk.Button(left, text="清空当前点", command=self.clear).pack(fill="x", pady=3)
        
        ttk.Separator(left).pack(fill="x", pady=8)
        ttk.Label(left, text="🔍 视图控制", font=("Microsoft YaHei", 9, "bold")).pack(anchor="w")
        ttk.Label(left, text="• 滚轮：放大/缩小\n• 右键拖动：平移图片\n• 双击画布：复位视图",
                  foreground="#555", font=("Microsoft YaHei", 8)).pack(anchor="w", pady=4)
        
        ttk.Separator(left).pack(fill="x", pady=8)
        ttk.Button(left, text="⑥ 保存该叶片全部关键帧JSON", command=self.save).pack(fill="x", pady=4)
        ttk.Label(left, textvariable=self.status, foreground="#2a5f49",
                  wraplength=260).pack(anchor="w", pady=6)

        # 右侧画布
        self.canvas = tk.Canvas(self.root, bg="#28353d", highlightthickness=0)
        self.canvas.grid(row=0, column=1, sticky="nsew")
        self.canvas.bind("<Configure>", lambda e: self.draw())
        self.canvas.bind("<Button-1>", self.add_point)
        
        # 缩放和平移事件
        self.canvas.bind("<MouseWheel>", self.on_zoom)  # Windows/MacOS
        self.canvas.bind("<Button-4>", self.on_zoom)    # Linux 滚轮上
        self.canvas.bind("<Button-5>", self.on_zoom)    # Linux 滚轮下
        self.canvas.bind("<Button-3>", self.start_pan)  # 右键按下
        self.canvas.bind("<B3-Motion>", self.do_pan)    # 右键拖动
        self.canvas.bind("<Double-Button-1>", self.reset_view)  # 双击复位
        
        self.root.protocol("WM_DELETE_WINDOW", self.close)

    def reset_view(self, event=None):
        """复位视图到默认缩放和位置"""
        self.zoom_factor = 1.0
        self.pan_offset = [0, 0]
        self.draw()

    def on_zoom(self, event):
        """处理鼠标滚轮缩放"""
        if self.source_image is None:
            return
        
        # 获取滚轮方向
        if event.num == 4 or event.delta > 0:  # 向上滚动，放大
            scale_factor = 1.1
        elif event.num == 5 or event.delta < 0:  # 向下滚动，缩小
            scale_factor = 0.9
        else:
            return
        
        # 限制缩放范围
        new_zoom = self.zoom_factor * scale_factor
        if new_zoom < 0.1 or new_zoom > 10.0:
            return
        
        # 以鼠标位置为中心缩放
        ox, oy, base_scale = self.view
        mouse_x = event.x - ox - self.pan_offset[0]
        mouse_y = event.y - oy - self.pan_offset[1]
        
        self.pan_offset[0] = mouse_x - mouse_x * scale_factor + self.pan_offset[0] * scale_factor
        self.pan_offset[1] = mouse_y - mouse_y * scale_factor + self.pan_offset[1] * scale_factor
        self.zoom_factor = new_zoom
        
        self.draw()

    def start_pan(self, event):
        """开始拖动平移"""
        self.drag_start = (event.x, event.y)

    def do_pan(self, event):
        """执行拖动平移"""
        if self.drag_start is None:
            return
        dx = event.x - self.drag_start[0]
        dy = event.y - self.drag_start[1]
        self.pan_offset[0] += dx
        self.pan_offset[1] += dy
        self.drag_start = (event.x, event.y)
        self.draw()

    def discard_ok(self):
        return not self.dirty or messagebox.askyesno("尚未保存",
                     "当前种子点还没保存，确定要放弃这些点吗？")

    def select_folder(self):
        if not self.discard_ok():
            return
        folder = filedialog.askdirectory(title="请选择俯视120帧图片所在的文件夹")
        if not folder:
            return
        try:
            paths = image_list(folder)
            if not paths:
                raise ValueError("此文件夹没有JPG/PNG图片。")
        except Exception as exc:
            messagebox.showerror("选择失败", str(exc))
            return
        self.folder, self.images = Path(folder).resolve(), paths
        self.listbox.delete(0, tk.END)
        for p in paths:
            self.listbox.insert(tk.END, p.name)
        self.frame_points = {}
        self.leaf_entry.configure(state="normal")
        self.points, self.dirty = [], False
        self.segment_start.set("1")
        self.segment_end.set(str(len(paths)))
        self.show(0)

    def on_select(self, event=None):
        selection = self.listbox.curselection()
        if selection:
            self.go(int(selection[0]))

    def go(self, index):
        if not self.images:
            return
        index = max(0, min(len(self.images)-1, index))
        if index == self.idx:
            return
        self.stash_current()
        self.show(index)

    def stash_current(self):
        if self.images:
            if self.points:
                self.frame_points[self.idx] = [list(p) for p in self.points]
            else:
                self.frame_points.pop(self.idx, None)

    def new_leaf(self):
        if not self.discard_ok():
            return
        self.frame_points, self.points, self.dirty = {}, [], False
        self.leaf_entry.configure(state="normal")
        self.status.set("已清空当前项目，请输入新叶片ID；已保存JSON不会删除。")
        self.draw()

    def load_project(self):
        if not self.discard_ok():
            return
        path = filedialog.askopenfilename(title="载入v1/v2/v3叶片提示JSON", filetypes=[("JSON", "*.json")])
        if not path:
            return
        try:
            # Reuse tracker validation: no GPU model is loaded by this import.
            from sam2_leaf_video_track_v3 import parse_prompt
            data, folder, images, anchor, leaf, coords, labels = parse_prompt(path)
            prompts = data["_validated_prompts"]
            self.folder, self.images = folder.resolve(), images
            self.frame_points = {q["frame_index"]: [[float(x), float(y), int(l)]
                for (x,y),l in zip(q["coords"],q["labels"])] for q in prompts}
            self.leaf_id.set(str(leaf))
            self.leaf_entry.configure(state="readonly")
            self.segment_start.set(str(data.get("segment_start", 1)))
            self.segment_end.set(str(data.get("segment_end", len(images))))
            self.listbox.delete(0, tk.END)
            for im in images:
                self.listbox.insert(tk.END, im.name)
            self.dirty = False
            self.show(anchor)
        except Exception as exc:
            messagebox.showerror("载入失败", str(exc))

    def show(self, index):
        self.idx = index
        self.points = [list(p) for p in self.frame_points.get(index, [])]
        with Image.open(self.images[index]) as im:
            self.source_image = im.convert("RGB")
        self.listbox.selection_clear(0, tk.END)
        self.listbox.selection_set(index)
        self.listbox.see(index)
        self.status.set(f"{self.images[index].name}（第{index+1}/{len(self.images)}帧）\n已有{len(self.frame_points)}个提示帧；切帧暂存，关闭前请保存JSON。")
        # 切换图片时复位视图
        self.reset_view()

    def draw(self):
        if self.source_image is None:
            return
        w, h = self.source_image.size
        cw, ch = max(2, self.canvas.winfo_width()), max(2, self.canvas.winfo_height())
        
        # 计算基础适应缩放
        base_scale = min((cw-25)/w, (ch-25)/h, 1.5)
        if base_scale <= 0:
            return
        
        # 应用用户缩放系数
        final_scale = base_scale * self.zoom_factor
        sw, sh = max(1, round(w*final_scale)), max(1, round(h*final_scale))
        
        # 计算居中位置（未平移时）
        ox, oy = (cw-sw)//2, (ch-sh)//2
        
        # 应用平移偏移
        ox += round(self.pan_offset[0])
        oy += round(self.pan_offset[1])
        
        resized = self.source_image.resize((sw, sh), Image.Resampling.LANCZOS)
        self.photo = ImageTk.PhotoImage(resized)
        self.canvas.delete("all")
        self.canvas.create_image(ox, oy, image=self.photo, anchor="nw")
        self.view = (ox, oy, final_scale)
        
        # 绘制种子点
        for x, y, label in self.points:
            xx, yy = ox+x*final_scale, oy+y*final_scale
            color = "#27e86e" if label else "#ff5959"
            self.canvas.create_oval(xx-6, yy-6, xx+6, yy+6,
                                    fill=color, outline="white", width=2)

    def canvas_to_image(self, event):
        ox, oy, scale = self.view
        x, y = round((event.x-ox)/scale), round((event.y-oy)/scale)
        w, h = self.source_image.size
        return (x, y) if 0 <= x < w and 0 <= y < h else None

    def add_point(self, event):
        if self.source_image is None:
            return
        
        # Shift+左键删除点
        if event.state & 0x0001:  # Shift键按下
            self.remove_point(event)
            return
        
        # 普通左键添加点
        xy = self.canvas_to_image(event)
        if xy is not None:
            try:
                if not 1 <= int(self.leaf_id.get()) <= 65534:
                    raise ValueError()
            except ValueError:
                messagebox.showerror("ID错误", "请先输入1～65534之间的叶片ID")
                return
            self.leaf_entry.configure(state="readonly")
            self.points.append([xy[0], xy[1], int(self.mode.get())])
            self.dirty = True
            self.draw()

    def remove_point(self, event):
        if not self.points:
            return
        xy = self.canvas_to_image(event)
        if xy is None:
            return
        ox, oy, scale = self.view
        pos = min(range(len(self.points)),
                  key=lambda i: (self.points[i][0]-xy[0])**2+
                                (self.points[i][1]-xy[1])**2)
        p = self.points[pos]
        if ((p[0]-xy[0])**2+(p[1]-xy[1])**2)**.5 * scale <= 20:
            self.points.pop(pos)
            self.dirty = True
            self.draw()

    def undo(self):
        if self.points:
            self.points.pop()
            self.dirty = True
            self.draw()

    def clear(self):
        if self.points and messagebox.askyesno("清空", "确定删除当前帧所有种子点？"):
            self.points.clear()
            self.dirty = True
            self.draw()

    def save(self):
        if not self.images:
            messagebox.showwarning("提示", "请先选择图片文件夹")
            return
        self.stash_current()
        try:
            leaf = int(self.leaf_id.get())
            start, end = int(self.segment_start.get()), int(self.segment_end.get())
            if not 1 <= leaf <= 65534 or not 1 <= start <= end <= len(self.images):
                raise ValueError("叶片ID或追踪范围不合法")
            indexes = sorted(self.frame_points)
            if not indexes:
                raise ValueError("请至少在一个关键帧标注正点")
            if any(not start <= i+1 <= end for i in indexes):
                raise ValueError("所有提示帧都必须在追踪范围内；请调整范围或清除范围外的点")
            if not any(p[2] == 1 for p in self.frame_points[indexes[0]]):
                raise ValueError("时间最早的提示帧必须有正点；后面的纠正帧允许仅有负点")
            prompts = []
            for i in indexes:
                pts = self.frame_points[i]
                prompts.append({"frame_index": i, "anchor_image": self.images[i].name,
                    "point_coords": [[p[0],p[1]] for p in pts], "point_labels": [p[2] for p in pts]})
            data = {"schema":"single_leaf_sam2_v3", "leaf_id":leaf,
                "images_dir":str(self.folder), "image_names":[p.name for p in self.images],
                "segment_start":start, "segment_end":end, "prompts":prompts}
            outdir = self.folder.parent/"sam2_leaf_groups"/"prompts"
            outdir.mkdir(parents=True, exist_ok=True)
            dst = outdir/f"L{leaf:02d}_multi_{start:03d}_{end:03d}.json"
            if dst.exists() and not messagebox.askyesno("覆盖提示", f"{dst.name}已存在，更新全部提示吗？"):
                return
            temporary = dst.with_suffix(".json.tmp")
            temporary.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding="utf-8")
            temporary.replace(dst)
            self.dirty = False
            messagebox.showinfo("已保存", f"{dst}\n共{len(prompts)}个提示帧。请使用v3跟踪脚本重新运行本段。")
            self.status.set(f"已保存{len(prompts)}个提示帧：{dst.name}")
        except Exception as exc:
            messagebox.showerror("保存失败", str(exc))

    def close(self):
        if self.discard_ok():
            self.root.destroy()


if __name__ == "__main__":
    LeafGUI().root.mainloop()