# Tomato-Leaflet-3D-Phenotyping
Occlusion-aware 3D tomato leaflet instance segmentation and phenotypic measurement.
首先通过gui_v3.py进行植株叶片标定，然后通过track_v3.py进行掩膜生成。同时将RGB图像交给colmap进行稀疏点云重建以及相机位姿计算。
将得到的稀疏点云、相机位姿以及原始RGB图像、掩膜以及标签文件上传到nerfstudio开始三维重建和实例融合
