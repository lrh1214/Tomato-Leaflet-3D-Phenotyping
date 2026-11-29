# Tomato-Leaflet-3D-Phenotyping
Occlusion-aware 3D tomato leaflet instance segmentation and phenotypic measurement.
首先通过gui_v3.py进行植株叶片标定，然后通过track_v3.py进行掩膜生成。同时将RGB图像交给colmap进行稀疏点云重建以及相机位姿计算。
将得到的稀疏点云、相机位姿以及原始RGB图像、掩膜以及标签文件上传到nerfstudio开始三维重建和实例融合
nerfstudio操作流程如下：
首先运行nerfstudio_mask_rebuild.py将mask转换成nerfstudio可识别的文件
然后执行：
ns-train splatfacto \
  --data /你数据存放的位置/nerfstudio_data \
  --output-dir /你数据存放的位置/outputs \
  --viewer.quit-on-train-completion True \
  --max-num-iterations 30000
  开始生成高斯模型
  
  然后执行：
  ns-export gaussian-splat \
  --load-config /你数据存放的位置/nerfstudio_data/splatfacto/你的文件名/config.yml \
  --output-dir /你数据存放的位置/exported_ply
  得到重建好的点云

  经过人工处理后执行 merge_leaf_masks_to_labels.py 代码将mask转换成标签文件
  最后执行 lift_instances_to_3d_v12_adaptive.py代码进行实例融合
  然后将融合后的PLY执行番茄叶片三维表型提取_v6.py代码即可得到每个带有标签叶片的长宽和倾角信息。
