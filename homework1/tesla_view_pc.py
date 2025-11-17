import open3d as o3d

def main():
    filename = "point_cloud_dlt.ply"  

    print(f"Loading point cloud: {filename}")
    pcd = o3d.io.read_point_cloud(filename)

    if len(pcd.points) == 0:
        print("ERROR: point cloud is empty or file not found!")
        return

    print(f"Loaded {len(pcd.points)} points.")
    o3d.visualization.draw_geometries(
        [pcd],
        window_name="Point Cloud Viewer",
        width=1280,
        height=720,
        point_show_normal=False
    )

if __name__ == "__main__":
    main()
