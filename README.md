# Tomato-Leaflet-3D-Phenotyping

Occlusion-aware 3D tomato leaflet instance segmentation and phenotypic measurement.

1. Annotate the tomato leaflets with `gui_v3.py`, then run `track_v3.py` to generate the masks. In parallel, process the original RGB images with COLMAP to reconstruct a sparse point cloud and estimate the camera poses.

2. Import the sparse point cloud, camera poses, original RGB images, masks, and label files into Nerfstudio for 3D reconstruction and instance fusion. First, run `nerfstudio_mask_rebuild.py` to convert the masks into a format Nerfstudio can read.

3. Train a Gaussian splatting model with Splatfacto.

   ```bash
   ns-train splatfacto \
     --data /path/to/your/data/nerfstudio_data \
     --output-dir /path/to/your/data/outputs \
     --viewer.quit-on-train-completion True \
     --max-num-iterations 30000
   ```

4. Export the reconstructed Gaussian splats as a PLY file.

   ```bash
   ns-export gaussian-splat \
     --load-config /path/to/your/data/nerfstudio_data/splatfacto/your_run_name/config.yml \
     --output-dir /path/to/your/data/exported_ply
   ```

5. After manual processing, run `merge_leaf_masks_to_labels.py` to convert the masks into label files. Then run `lift_instances_to_3d_v12_adaptive.py` to fuse the leaflet instances in 3D.

6. Run `番茄叶片三维表型提取_v6.py` on the fused PLY file to measure the length, width, and inclination angle of each labeled leaflet.
